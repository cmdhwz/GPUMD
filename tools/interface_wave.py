"""Directional projections of dump_interface_atoms onto external traveling modes."""
import argparse
from pathlib import Path
import warnings
import numpy as np

C = 1.0364269656262175e-4  # amu A^2/ps^2 in eV
HBAR = 6.582119569e-4  # eV ps


def reference(path):
    names = ('atom_id', 'mass_amu', 'equilibrium_A', 'eigenvectors', 'omega_rad_ps', 'vg_z_A_ps', 'partner', 'volume_A3')
    with np.load(path, allow_pickle=False) as f:
        r = {k: np.asarray(f[k]) for k in names}
    ids, mass, eq, e, w, vg, p, volume = (r[k] for k in names)
    n = ids.size
    if ids.ndim != 1 or not n or ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids > 2**53) or np.any(np.diff(ids.astype(float)) <= 0):
        raise ValueError('atom_id must be strictly increasing nonnegative integers')
    if e.ndim != 2 or e.shape[1] != 3*n or not len(e):
        raise ValueError('invalid eigenvector shape')
    m = len(e)
    if mass.shape != (n,) or eq.shape != (n, 3) or w.shape != (m,) or vg.shape != (m,) or p.shape != (m,) or volume.shape != ():
        raise ValueError('invalid reference shapes')
    if any(np.iscomplexobj(x) for x in (mass, eq, w, vg, p, volume)) or any(not np.all(np.isfinite(x)) for x in (mass, eq, e, w, vg, p, volume)):
        raise ValueError('invalid reference values')
    if np.any(mass <= 0) or np.any(w <= 0) or volume <= 0 or p.dtype.kind not in 'iu' or np.any(p < 0) or np.any(p >= m):
        raise ValueError('invalid masses, frequencies, volume, or partner indices')
    p = p.astype(int)
    if np.any(p[p] != np.arange(m)) or np.any(p == np.arange(m)):
        raise ValueError('partner must be a distinct involution')
    if not np.allclose(e @ e.conj().T, np.eye(m), atol=1e-7, rtol=1e-7):
        raise ValueError('eigenvectors must be orthonormal')
    phase = np.sum(e[p] * e, axis=1)
    if not np.allclose(abs(phase), 1, atol=1e-7) or not np.allclose(e[p], phase[:, None]*e.conj(), atol=1e-7) or not np.allclose(w[p], w) or not np.allclose(vg[p], -vg):
        raise ValueError('inconsistent time reversal partners')
    r['partner'] = p
    r['_sqrt_mass'] = np.sqrt(r['mass_amu'])[:, None]
    r['_projection_basis'] = r['eigenvectors'].conj().T
    return r


def frames(path, ids, block_frames):
    if block_frames < 1:
        raise ValueError('block_frames must be positive')
    n = len(ids)
    last = (-1, 0, -np.inf)
    with open(path) as f:
        while True:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                a = np.loadtxt(f, max_rows=n*block_frames, ndmin=2)
            if not a.size:
                break
            if a.shape[1] != 17 or len(a) % n or not np.all(np.isfinite(a)):
                raise ValueError('dump must contain finite complete 17-column frames')
            a = a.reshape(-1, n, 17)
            for b in a:
                x = b[0, :3]
                if x[0] != last[0]+1 or x[1] != np.floor(x[1]) or x[1] <= last[1] or x[2] <= last[2] or not np.all(b[:, :3] == x) or not np.array_equal(b[:, 3], ids):
                    raise ValueError('inconsistent frame, step, time, or atom IDs')
                last = x
            yield a
    if last[0] < 0:
        raise ValueError('empty dump')


def amplitudes(block, r):
    n = len(r['atom_id'])
    if '_sqrt_mass' not in r:
        r['_sqrt_mass'] = np.sqrt(r['mass_amu'])[:, None]
    if '_projection_basis' not in r:
        r['_projection_basis'] = r['eigenvectors'].conj().T
    root = r['_sqrt_mass']
    basis = r['_projection_basis']
    q = ((block[:, :, 7:10] - r['equilibrium_A'])*root).reshape(-1, 3*n) @ basis
    v = (block[:, :, 10:13]*root).reshape(-1, 3*n) @ basis
    w = r['omega_rad_ps']
    return (w*q + 1j*v)/np.sqrt(2*w)


def process(dump, ref, output, block_frames=64):
    paths = [Path(x).resolve() for x in (dump, ref, output)]
    if len(set(paths)) != 3:
        raise ValueError('paths must be distinct')
    r = reference(ref)
    m = len(r['omega_rad_ps'])
    created = False
    try:
        with open(output, 'x') as out:
            created = True
            out.write('# frame step time_ps mode vg_z_A_ps amplitude_real amplitude_imag energy_eV occupation_classical flux_eV_ps_A2\n')
            for b in frames(dump, r['atom_id'], block_frames):
                a = amplitudes(b, r)
                energy = C*r['omega_rad_ps']*abs(a)**2
                flux = energy*r['vg_z_A_ps']/r['volume_A3']
                outdata = np.column_stack((np.repeat(b[:, 0, :3], m, axis=0), np.tile(np.arange(m), len(b)), np.tile(r['vg_z_A_ps'], len(b)), a.real.ravel(), a.imag.ravel(), energy.ravel(), (energy/(HBAR*r['omega_rad_ps'])).ravel(), flux.ravel()))
                np.savetxt(out, outdata, fmt=['%d','%d','%.17g','%d']+['%.17g']*6)
    except BaseException:
        if created:
            Path(output).unlink(missing_ok=True)
        raise




def frame_stream(path, r, block_frames=64):
    for block in frames(path, r['atom_id'], block_frames):
        a = amplitudes(block, r)
        for row, amp in zip(block, a):
            yield (row[0, :3], amp)

def _check_paths(inputs, outputs):
    ins = [Path(p).resolve() for p in inputs]
    outs = [Path(p).resolve() for p in outputs]
    if len(set(outs)) != len(outs) or set(ins) & set(outs):
        raise ValueError('input and output paths must be distinct')
    if any((p.exists() for p in outs)):
        raise FileExistsError('output already exists')

def summarize(dump, ref, output, bulk=None, sed=None, max_frames=100000):
    inputs = [dump, ref] + ([bulk] if bulk else [])
    outputs = [output] + ([sed] if sed else [])
    _check_paths(inputs, outputs)
    if max_frames < 2:
        raise ValueError('max_frames must be at least two')
    r = reference(ref)
    w = r['omega_rad_ps']
    vg = r['vg_z_A_ps']
    p = r['partner']
    m = len(w)
    sums = np.zeros((3, m), float)
    cross = np.zeros(m, complex)
    bulk_energy = np.zeros(m)
    series = []
    times = []
    streams = [frame_stream(dump, r)] + ([frame_stream(bulk, r)] if bulk else [])
    import itertools
    for group in itertools.zip_longest(*streams):
        if any((item is None for item in group)):
            raise ValueError('bulk trajectory length mismatch')
        frame, a = group[0]
        if bulk and (not np.allclose(frame, group[1][0], rtol=0, atol=1e-10)):
            raise ValueError('bulk timeline mismatch')
        if len(times) >= max_frames:
            raise ValueError('max_frames exceeded')
        times.append(frame[2])
        energy = C * w * abs(a) ** 2
        sums[0] += energy
        sums[1] += abs(a) ** 2
        sums[2] += abs(a[p]) ** 2
        cross += a * np.conj(a[p])
        if bulk:
            bulk_energy += C * w * abs(group[1][1]) ** 2
        if sed:
            series.append(a)
    if len(times) < 2 or not np.allclose(np.diff(times), times[1] - times[0], rtol=1e-07, atol=1e-12):
        raise ValueError('uniform time and at least two frames required')
    energy = sums[0] / len(times)
    occ = energy / (HBAR * w)
    bulk_energy = bulk_energy / len(times) if bulk else np.full(m, np.nan)
    denom = np.sqrt(sums[1] * sums[2])
    coherence = np.divide(cross, denom, out=np.full(m, np.nan + 1j * np.nan), where=denom > 0)
    selected = np.flatnonzero((np.arange(m) < p) & (vg != 0))
    if not len(selected):
        raise ValueError('no nonzero-velocity partner pairs')
    plus = np.where(vg[selected] > 0, selected, p[selected])
    minus = p[plus]
    with open(output, 'x') as f:
        f.write('# plus_mode minus_mode vg_plus_A_ps E_plus_eV E_minus_eV E_even_eV E_odd_eV occupation_plus occupation_minus flux_plus_eV_ps_A2 flux_minus_eV_ps_A2 bulk_E_plus_eV bulk_E_minus_eV excess_E_plus_eV excess_E_minus_eV cross_coherence_real cross_coherence_imag cross_coherence_abs frames occupation_even occupation_odd excess_occ_plus excess_occ_minus excess_flux_plus_eV_ps_A2 excess_flux_minus_eV_ps_A2\n')
        for i, j in zip(plus, minus):
            vals = [i, j, vg[i], energy[i], energy[j], (energy[i] + energy[j]) / 2, (energy[i] - energy[j]) / 2, occ[i], occ[j], energy[i] * vg[i] / r['volume_A3'], energy[j] * vg[j] / r['volume_A3'], bulk_energy[i], bulk_energy[j], energy[i] - bulk_energy[i], energy[j] - bulk_energy[j], coherence[i].real, coherence[i].imag, abs(coherence[i]), len(times), (occ[i] + occ[j]) / 2, (occ[i] - occ[j]) / 2, (energy[i] - bulk_energy[i]) / (HBAR * w[i]), (energy[j] - bulk_energy[j]) / (HBAR * w[j]), (energy[i] - bulk_energy[i]) * vg[i] / r['volume_A3'], (energy[j] - bulk_energy[j]) * vg[j] / r['volume_A3']]
            f.write(' '.join((str(v) for v in vals)) + '\n')
    if sed:
        try:
            dt = times[1] - times[0]
            if np.any(w >= np.pi / dt):
                raise ValueError('sampling aliases one or more mode frequencies')
            a = np.asarray(series)
            freq = -np.fft.fftfreq(len(a), dt)
            order = np.argsort(freq)
            freq = freq[order]
            power = abs(np.fft.fft(a, axis=0)[order]) ** 2 / len(a) ** 2
            peak = np.argmax(power, axis=0)
            width = np.full(m, np.nan)
            flag = np.full(m, 'unresolved', dtype='U20')
            resolution = 1 / (len(a) * dt)
            for j, k in enumerate(peak):
                if power[k, j] <= 0:
                    flag[j] = 'zero_power'
                    continue
                if k == 0 or k == len(freq) - 1:
                    flag[j] = 'edge'
                    continue
                half = power[k, j] / 2
                left = k
                right = k
                while left > 0 and power[left, j] >= half:
                    left -= 1
                while right < len(freq) - 1 and power[right, j] >= half:
                    right += 1
                if left == 0 or right == len(freq) - 1:
                    flag[j] = 'edge'
                    continue
                left_cross = freq[left] + (half - power[left, j]) * (freq[left + 1] - freq[left]) / (power[left + 1, j] - power[left, j])
                right_cross = freq[right - 1] + (half - power[right - 1, j]) * (freq[right] - freq[right - 1]) / (power[right, j] - power[right - 1, j])
                width[j] = right_cross - left_cross
                flag[j] = 'resolved' if width[j] > 2 * resolution else 'resolution_limited'
            sed_created = False
            with open(sed, 'xb') as f:
                sed_created = True
                np.savez(f, frequency_THz=freq, power=power, peak_THz=freq[peak], fwhm_grid_THz=width, resolution_THz=resolution, flag=flag)
        except BaseException:
            Path(output).unlink(missing_ok=True)
            if locals().get('sed_created', False):
                Path(sed).unlink(missing_ok=True)
            raise

def response(perturbed, controls, injected, ref, output):
    if not perturbed or len(perturbed) != len(controls) or len(perturbed) != len(injected) or any((not np.isfinite(v) or v <= 0 for v in injected)):
        raise ValueError('each pair requires a positive injected energy')
    _check_paths([ref] + perturbed + controls, [output])
    r = reference(ref)
    m = len(r['omega_rad_ps'])
    streams = [frame_stream(p, r) for pair in zip(perturbed, controls) for p in pair]
    import itertools
    created = False
    try:
        with open(output, 'x') as f:
            created = True
            f.write('# frame step time_ps mode mean_delta_energy_per_injected_eV se pairs\n')
            for items in itertools.zip_longest(*streams):
                if any((x is None for x in items)):
                    raise ValueError('response trajectory lengths differ')
                frame = items[0][0]
                if any((not np.allclose(frame, x[0], rtol=0, atol=1e-10) for x in items[1:])):
                    raise ValueError('response timeline mismatch')
                d = np.array([C * r['omega_rad_ps'] * (abs(items[2 * i][1]) ** 2 - abs(items[2 * i + 1][1]) ** 2) / e for i, e in enumerate(injected)])
                avg = d.mean(axis=0)
                se = d.std(axis=0, ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.full(m, np.nan)
                np.savetxt(f, np.column_stack((np.tile(frame, (m, 1)), np.arange(m), avg, se, np.full(m, len(d)))), fmt=['%d', '%d', '%.17g', '%d', '%.17g', '%.17g', '%d'])
    except BaseException:
        if created:
            Path(output).unlink(missing_ok=True)
        raise

def wavepacket(model, ref, amplitude_file, output, report):
    import re, json
    _check_paths([model, ref, amplitude_file], [output, report])
    r = reference(ref)
    with np.load(amplitude_file, allow_pickle=False) as f:
        amp = np.asarray(f['amplitude'])
    w = r['omega_rad_ps']
    n = len(r['atom_id'])
    if amp.shape != w.shape or not np.all(np.isfinite(amp)):
        raise ValueError('amplitude must have one finite complex value per mode')
    lines = Path(model).read_text().splitlines()
    if len(lines) < 2:
        raise ValueError('invalid model')
    count = int(lines[0])
    match = re.search('(?:^|\\s)Properties=(?:"([^"]+)"|(\\S+))', lines[1])
    if len(lines) != count + 2 or not match:
        raise ValueError('invalid extxyz model')
    parts = (match.group(1) or match.group(2)).split(':')
    if len(parts) % 3:
        raise ValueError('invalid Properties')
    fields = {}
    offset = 0
    for name, kind, size in zip(parts[::3], parts[1::3], parts[2::3]):
        size = int(size)
        if name in fields or size < 1:
            raise ValueError('invalid Properties')
        fields[name] = (offset, size, kind)
        offset += size
    for name, size in (('pos', 3), ('vel', 3), ('mass', 1)):
        if name not in fields or fields[name][1] != size:
            raise ValueError('model requires pos, vel and mass')
    rows = [line.split() for line in lines[2:]]
    if any((len(row) != offset for row in rows)):
        raise ValueError('invalid atom row')
    idx = np.asarray(r['atom_id'], dtype=int)
    if np.any(idx >= count):
        raise ValueError('reference atom missing from model')
    pos = np.array([[float(x) for x in rows[i][fields['pos'][0]:fields['pos'][0] + 3]] for i in idx])
    vel = np.array([[float(x) for x in rows[i][fields['vel'][0]:fields['vel'][0] + 3]] for i in idx]) * 1000
    mass = np.array([float(rows[i][fields['mass'][0]]) for i in idx])
    if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(vel)) or (not np.allclose(mass, r['mass_amu'], rtol=1e-09, atol=1e-09)):
        raise ValueError('model mass or state mismatch')
    base = np.zeros((1, n, 17))
    base[0, :, 7:10] = pos
    base[0, :, 10:13] = vel
    a0 = amplitudes(base, r)[0]
    field = amp / np.sqrt(2 * w) @ r['eigenvectors']
    fieldv = -1j * w * amp / np.sqrt(2 * w) @ r['eigenvectors']
    delta = 2 * field.real.reshape(n, 3) / np.sqrt(mass)[:, None]
    deltav = 2 * fieldv.real.reshape(n, 3) / np.sqrt(mass)[:, None]
    injection = float(np.sum(C * w * (abs(a0 + amp) ** 2 - abs(a0) ** 2)))
    for j, i in enumerate(idx):
        for k in range(3):
            rows[i][fields['pos'][0] + k] = format(pos[j, k] + delta[j, k], '.17g')
            rows[i][fields['vel'][0] + k] = format((vel[j, k] + deltav[j, k]) / 1000, '.17g')
    created = []
    try:
        with open(output, 'x') as f:
            created.append(output)
            f.write('\n'.join(lines[:2] + [' '.join(row) for row in rows]) + '\n')
        with open(report, 'x') as f:
            created.append(report)
            json.dump({'harmonic_injection_eV': injection, 'pure_packet_eV': float(np.sum(C * w * abs(amp) ** 2)), 'interference_eV': injection - float(np.sum(C * w * abs(amp) ** 2))}, f, indent=2)
    except BaseException:
        for path in created:
            Path(path).unlink(missing_ok=True)
        raise

def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] in ('summary', 'response', 'wavepacket'):
        action = sys.argv[1]
        p = argparse.ArgumentParser(description=__doc__)
        if action == 'summary':
            p.add_argument('dump')
            p.add_argument('reference')
            p.add_argument('output')
            p.add_argument('--bulk')
            p.add_argument('--sed')
            p.add_argument('--max-frames', type=int, default=100000)
            a = p.parse_args(sys.argv[2:])
            summarize(a.dump, a.reference, a.output, a.bulk, a.sed, a.max_frames)
        elif action == 'response':
            p.add_argument('reference')
            p.add_argument('output')
            p.add_argument('--perturbed', action='append', required=True)
            p.add_argument('--control', action='append', required=True)
            p.add_argument('--injected-eV', action='append', type=float, required=True)
            a = p.parse_args(sys.argv[2:])
            response(a.perturbed, a.control, a.injected_eV, a.reference, a.output)
        else:
            p.add_argument('model')
            p.add_argument('reference')
            p.add_argument('amplitude')
            p.add_argument('output')
            p.add_argument('report')
            a = p.parse_args(sys.argv[2:])
            wavepacket(a.model, a.reference, a.amplitude, a.output, a.report)
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument('dump')
        p.add_argument('reference')
        p.add_argument('output')
        p.add_argument('--block-frames', type=int, default=64)
        a = p.parse_args()
        process(a.dump, a.reference, a.output, a.block_frames)
if __name__ == '__main__':
    main()
