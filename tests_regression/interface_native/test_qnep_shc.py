"""python test_qnep_shc.py <gpumd> <gpumd-wpe> [working-root]"""
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
A = 8.01812369098979
L = 3 * A


def rows(path):
    return [[float(x) for x in line.split()] for line in path.read_text().splitlines()
            if line.strip() and not line.startswith('#')]


def structure():
    lines = (ROOT / 'tests_pytest/fixtures/structures/BaTiO3-nat40-rattled.xyz').read_text().splitlines()
    atoms = [line.split()[:4] for line in lines[2:]]
    assert len(atoms) == 40
    out = ['1080', f'Lattice="{L} 0 0 0 {L} 0 0 0 {L}" Properties=species:S:1:pos:R:3:group:I:2 pbc="T T T"']
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for element, x, y, z in atoms:
                    xyz = [(float(v) + offset * A + 0.5) % L for v, offset in zip((x, y, z), (i, j, k))]
                    bath = 0 if xyz[2] < L / 6 else 1 if xyz[2] >= 5 * L / 6 else 2
                    out.append(f'{element} {xyz[0]:.8f} {xyz[1]:.8f} {xyz[2]:.8f} {bath} 0')
    return '\n'.join(out) + '\n'


def prepare(path, mode, solver, heat):
    path.mkdir()
    (path / 'model.xyz').write_text(structure())
    (path / 'geometry.in').write_text(
        f'axis z\nbin_width_A {L / 6}\ninterfaces 0\n'
        f'sampling_planes 3 0 {A + 2e-8} {2 * A + 4e-8}\n'
        'material_group 1\nbath_groups 0 0 1\n')
    model = ROOT / f'tests_pytest/fixtures/models/qnep_mode{mode}_BaTiO3.txt'
    # Resolve the two stochastic half kicks while keeping a 4 fs bath relaxation time.
    dt = 0.05 if heat else 0.2
    # Match common.cuh and the integrator's fs-to-internal round trip at the strict upper bound.
    nyquist = 3.14159265358979 / (dt / 10.18051 * 10.18051 / 1000)
    ensemble = ('heat_ttm 300 80 20 0 1 0 2 1.0 1.0 0.005 0.02 0.0 100.0 '
                '1 1 6 300 ttm_out_interval 1 ttm_work 1') if heat else 'nve'
    (path / 'run.in').write_text(
        f'potential {model}\nkspace {solver}\nvelocity 300 seed 20260916\ntime_step {dt}\n'
        f'ensemble {ensemble}\ninterface_geometry geometry.in test\n'
        'compute_interface_profile 1 1 no profile.out\n'
        'compute_interface_dos 1 2 4 65 100 1 5 -1 vdos\n'
        'dump_interface_atoms 1 2 1 2 local\n'
        f'compute_interface_shc 1 4 16 65 {nyquist:.17g} 1.0 flux\nrun 64\n')


def verify(path, heat):
    profile, flux = rows(path / 'profile.out'), rows(path / 'flux_plane_flux.out')
    steps = 64
    assert len(profile) == 6 * steps and len(flux) == 3 * steps
    assert all(all(math.isfinite(x) for x in r[:17]) for r in profile)
    assert all(all(math.isfinite(x) for x in r[:5]) for r in flux)
    q = {(int(r[0]), int(r[2])): r[3] for r in flux}
    times = {int(r[0]): r[1] for r in flux}
    assert len(q) == 3 * steps and set(times) == set(range(1, steps + 1))
    spectra = rows(path / 'flux_shc_blocks.out')
    assert len(spectra) == (steps // 16) * 3 * 65
    for base in range(0, len(spectra), 65):
        block = spectra[base:base + 65]
        assert all(len(r) == 11 and all(math.isfinite(v) for v in r) for r in block)
        integral = sum((b[5] - a[5]) * (a[10] + b[10]) / 2 for a, b in zip(block, block[1:]))
        scale = max(1.0, abs(integral), abs(block[0][6]))
        assert abs(integral - block[0][6]) <= 2e-7 * scale, (path, integral, block[0][6])
    energy = {(int(r[0]), int(r[3])): r[11] + r[12] for r in profile}
    assert len(energy) == 6 * steps
    if heat:
        assert all(math.isfinite(v) for r in flux for v in r[-2:])
        assert all(math.isfinite(v) for r in profile for v in r[-2:])
        bath = {int(r[0]): r[-2:] for r in profile}
        assert all(all(math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10)
                       for a, b in zip(r[-2:], bath[int(r[0])])) for r in flux)
        exchange = rows(path / 'ttm_energy_exchange.out')
        assert exchange and all(len(r) == 5 and all(math.isfinite(v) for v in r) for r in exchange)
        assert any(abs(r[3]) > 1e-12 for r in exchange) and any(abs(r[4]) > 1e-12 for r in exchange)
        # Electron cells and reference bins coincide here. The lattice receives
        # actual kick work and loses the signed bath counters.
        assert len(exchange) == 6 * (steps + 1)
        for step in times:
            energy[step, 0] += bath[step][0]
            energy[step, 5] += bath[step][1]
            for cell in range(6):
                row = exchange[step * 6 + cell]
                assert row[:3] == [1, 1, cell + 1]
                energy[step, cell] -= row[3]
    worst = 0.0
    for slab in range(3):
        initial = energy[1, 2 * slab] + energy[1, 2 * slab + 1]
        integral = 0.0
        activity = 0.0
        for step in range(2, steps + 1):
            prev = q[step - 1, slab] - q[step - 1, (slab + 1) % 3]
            now = q[step, slab] - q[step, (slab + 1) % 3]
            dt = times[step] - times[step - 1]
            assert dt > 0
            integral += 0.5 * (prev + now) * dt
            activity += 0.5 * (abs(prev) + abs(now)) * dt
            delta = energy[step, 2 * slab] + energy[step, 2 * slab + 1] - initial
            worst = max(worst, abs(delta - integral))
            assert abs(delta - integral) <= 1e-3 + 0.1 * abs(integral), (path, slab, step, delta, integral)
        assert activity > 1e-5, (path, slab, activity)
    print(f'{path.name}: max slab residual {worst:.9g} eV', flush=True)
    return [q[s, p] for s in range(1, steps + 1) for p in range(3)]


def distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))) / max(1e-30, math.sqrt(sum(x * x for x in a)))


def run(root, exe, name, mode, solver, heat):
    path = root / name
    prepare(path, mode, solver, heat)
    result = subprocess.run([str(exe)], cwd=path, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (path / 'run.log').write_text(result.stdout)
    assert result.returncode == 0, (path, result.returncode, result.stdout[-4000:])
    real_gpus = os.environ.get('GPUMD_TEST_REAL_GPUS')
    if real_gpus:
        assert real_gpus in ('2', '3') and os.environ.get('GPUMD_QNEP_GPUS') == real_gpus
        assert f'Distributed qNEP: {real_gpus} spatial domains' in result.stdout
        if solver.startswith('pppm'):
            for rank in range(int(real_gpus)):
                assert f'PPPM rank {rank} GPU {rank}:' in result.stdout, (name, rank, result.stdout[-4000:])
        if '_wpe_' in name:
            assert 'WPE library is not used for force calculation' in result.stdout
    return verify(path, heat)


def main():
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    exes = [Path(x).resolve(strict=True) for x in sys.argv[1:3]]
    parent = Path(sys.argv[3]).resolve(strict=True) if len(sys.argv) == 4 else None
    with tempfile.TemporaryDirectory(prefix='qnep_shc_', dir=parent) as temp:
        root = Path(temp)
        values = {}
        for mode in (1, 2):
            for backend, exe in zip(('native', 'wpe'), exes):
                for key, solver in (('ewald', 'ewald'), ('pppm1', 'pppm 1.0'), ('pppm05', 'pppm 0.5')):
                    values[mode, backend, key] = run(root, exe, f'{mode}_{backend}_{key}', mode, solver, False)
                    run(root, exe, f'{mode}_{backend}_{key}_heat', mode, solver, True)
                reference = values[mode, backend, 'ewald']
                coarse = distance(reference, values[mode, backend, 'pppm1'])
                fine = distance(reference, values[mode, backend, 'pppm05'])
                print(f'mode={mode} backend={backend} PPPM relative L2: 1.0={coarse:.9g} 0.5={fine:.9g}', flush=True)
                if fine >= coarse:
                    rerun = [run(root, exe, f'{mode}_{backend}_{key}_rerun', mode, solver, False)
                             for key, solver in (('ewald', 'ewald'), ('pppm1', 'pppm 1.0'), ('pppm05', 'pppm 0.5'))]
                    print(f'independent rerun PPPM relative L2: 1.0={distance(rerun[0], rerun[1]):.9g} 0.5={distance(rerun[0], rerun[2]):.9g}', flush=True)
                    raise AssertionError((mode, backend, coarse, fine))
            for key, solver in (('ewald', 'ewald'), ('pppm1', 'pppm 1.0'), ('pppm05', 'pppm 0.5')):
                error = distance(values[mode, 'native', key], values[mode, 'wpe', key])
                print(f'mode={mode} solver={key} backend relative L2={error:.9g}', flush=True)
                if error > 1e-4:
                    a = run(root, exes[0], f'{mode}_{key}_native_rerun', mode, solver, False)
                    b = run(root, exes[1], f'{mode}_{key}_wpe_rerun', mode, solver, False)
                    print(f'independent rerun relative L2={distance(a, b):.9g}', flush=True)
                    raise AssertionError((mode, key, error))
    print('qNEP SHC integration checks passed')


if __name__ == '__main__':
    main()
