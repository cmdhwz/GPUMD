"""Analyze complete interface SHC blocks from one run or restarted segments."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from interface_vdos import band_matrix, header, same_geometry, segments

EDGES = [0, 6, 6.5, 7.5, 9, 10.5, 12.5, 25]


def integrate(x, y, lo, hi):
    if lo < x[0]-1e-9 or hi > x[-1]+1e-9 or not lo < hi:
        raise ValueError('band outside frequency grid')
    xx = np.r_[lo, x[(x > lo) & (x < hi)], hi]
    return np.trapezoid(np.interp(xx, x, y), xx)


def read_run(path, skip, batch, edges):
    if not np.isfinite(skip) or not np.isfinite(batch) or skip < 0 or batch <= 0 or skip+batch <= skip or len(edges) < 2 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
        raise ValueError('invalid skip, batch or frequency edges')
    blocks = []
    offset = 0.
    geometry = None
    global_period = None
    for directory in segments(path):
        g = json.loads((directory/'geom_geometry.json').read_text())
        if geometry is None:
            geometry = g
        if not same_geometry(g, geometry):
            raise ValueError('inconsistent geometry')
        planes = np.asarray(g['sampling_planes_A'])
        if len(planes) < 2 or np.any(np.diff(planes) <= 0) or g['cross_section_A2'] <= 0:
            raise ValueError('invalid geometry')
        profile_header = header(directory/'profile.out')
        if 'compute_interface_profile version 3' not in profile_header or 'bath_energy_sign system_to_bath' not in profile_header:
            raise ValueError('profile version or bath sign unsupported')
        prof = np.loadtxt(directory/'profile.out', ndmin=2)
        shc_header = header(directory/'flux_shc_blocks.out')
        plane_line = next((line for line in shc_header.splitlines() if line.startswith('# sampling_planes_A ')), None)
        if plane_line is None or not np.allclose(np.fromstring(plane_line.removeprefix('# sampling_planes_A '), sep=' '), planes):
            raise ValueError('SHC plane metadata mismatch')
        shc = np.loadtxt(directory/'flux_shc_blocks.out', ndmin=2)
        flux_header = header(directory/'flux_plane_flux.out')
        if 'system_to_bath sign' not in flux_header:
            raise ValueError('plane flux bath sign unsupported')
        plane_line = next((line for line in flux_header.splitlines() if line.startswith('# sampling_planes_A ')), None)
        if plane_line is None or not np.allclose(np.fromstring(plane_line.removeprefix('# sampling_planes_A '), sep=' '), planes):
            raise ValueError('plane flux metadata mismatch')
        flux = np.loadtxt(directory/'flux_plane_flux.out', ndmin=2)
        nbin, np_ = g['bin_count'], len(planes)
        if prof.shape[1] != 19 or len(prof) % nbin or shc.shape[1] != 11 or flux.shape[1] != 7 or len(flux) % np_:
            raise ValueError('truncated or malformed input')
        pr = prof.reshape(-1, nbin, 19)
        fl = flux.reshape(-1, np_, 7)
        if not np.all(pr[:, :, 3] == np.arange(nbin)) or not np.all(fl[:, :, 2] == np.arange(np_)):
            raise ValueError('incomplete bin or plane rows')
        if not np.allclose(pr[:, :, 4], np.asarray(g['bin_edges_A'])[:-1], atol=1e-7) or not np.allclose(pr[:, :, 5], np.asarray(g['bin_edges_A'])[1:], atol=1e-7):
            raise ValueError('profile geometry mismatch')
        if not np.allclose(pr[:, :, 1:3], pr[:, :1, 1:3]) or np.any(pr[:, :, 10] < 0) or np.any(pr[:, :, 15] <= 0) or not np.all(np.isfinite(pr[:, :, [10, 11, 12, 15, 17, 18]])):
            raise ValueError('invalid profile occupancy or energy')
        if not np.allclose(pr[:, :, 0], pr[:, :1, 0]) or not np.allclose(fl[:, :, 1], fl[:, :1, 1]) or np.any(np.diff(pr[:, 0, 1]) <= 0) or np.any(np.diff(fl[:, 0, 1]) <= 0):
            raise ValueError('inconsistent sample times')
        if not np.allclose(fl[:, :, 5:7], fl[:, :1, 5:7]):
            raise ValueError('inconsistent bath counters')
        if not np.all(np.isfinite(shc)) or not np.all(np.isfinite(fl)):
            raise ValueError('non-finite flux')
        times = pr[:, 0, 1]
        if len(fl) < 2 or not np.allclose(np.diff(fl[:, 0, 1]), fl[1, 0, 1]-fl[0, 0, 1]) or not np.isclose(times[-1], fl[-1, 0, 1]):
            raise ValueError('profile and flux segment durations differ')
        ids, starts, block_counts = np.unique(shc[:, 0], return_index=True, return_counts=True)
        if not np.array_equal(ids, np.arange(len(ids))) or not np.array_equal(starts, np.r_[0, np.cumsum(block_counts)[:-1]]):
            raise ValueError('missing SHC blocks')
        sample_times = fl[:, 0, 1]
        edge_indices = [int(np.argmin(abs(np.asarray(g['bin_edges_A'])-z))) for z in planes]
        if not np.allclose(np.asarray(g['bin_edges_A'])[edge_indices], planes, atol=1e-7):
            raise ValueError('storage requires planes aligned with bin edges')
        frequency_grid = None
        matrix = None
        previous_end = 0.
        previous_period = None
        for bid, first_row, row_count in zip(ids, starts, block_counts):
            block = shc[first_row:first_row+row_count]
            if not np.all(block[:, 0] == bid):
                raise ValueError('noncontiguous SHC block')
            plane_counts = [np.count_nonzero(block[:, 4] == i) for i in range(np_)]
            if not plane_counts[0] or len(set(plane_counts)) != 1 or sum(plane_counts) != len(block):
                raise ValueError('missing SHC plane rows')
            b = block.reshape(np_, plane_counts[0], 11)
            if not np.all(b[:, :, 4] == np.arange(np_)[:, None]) or not np.allclose(b[:, :, 1:4], b[:1, :1, 1:4]):
                raise ValueError('malformed SHC block')
            x = b[0, :, 5]
            if len(x) < 2 or np.any(np.diff(x) <= 0) or not np.allclose(b[:, :, 5], x):
                raise ValueError('inconsistent frequency grid')
            dt = b[0, 1, 5]-x[0]
            if not np.allclose(np.diff(x), dt):
                raise ValueError('nonuniform frequency grid')
            end = offset+b[0, 0, 2]
            sample_dt = fl[1, 0, 1]-fl[0, 0, 1]
            period = b[0, 0, 3]*sample_dt
            local_end = b[0, 0, 2]
            if not np.isclose(b[0, 0, 1], local_end-period+sample_dt) or not np.isclose(local_end-period, previous_end) or (previous_period is not None and not np.isclose(period, previous_period)):
                raise ValueError('SHC block start or duration inconsistent')
            if global_period is not None and not np.isclose(period, global_period):
                raise ValueError('SHC period changed across segments')
            previous_end, previous_period, global_period = local_end, period, period
            if not np.isclose(x[0], 0, atol=1e-9) or not np.isclose(x[-1], np.pi/sample_dt, rtol=1e-8):
                raise ValueError('full-grid closure requires zero to Nyquist frequency')
            start = end-period
            if frequency_grid is None or not np.array_equal(x, frequency_grid):
                frequency_grid = x.copy()
                matrix = np.pi*band_matrix(x, [(2*np.pi*lo, 2*np.pi*hi) for lo, hi in zip(edges[:-1], edges[1:])] + [(x[0], x[-1])])
            integrals = b[:, :, 10] @ matrix.T
            band, full = integrals[:, :-1], integrals[:, -1]
            if not np.allclose(full, b[:, 0, 9], rtol=2e-8, atol=5):
                raise ValueError('SHC grid integral mismatch')
            # Sampled mean over the same complete block.
            first = np.searchsorted(sample_times, local_end-period+1e-9, side='right')
            stop = np.searchsorted(sample_times, local_end+1e-9, side='right')
            if stop-first != int(b[0, 0, 3]):
                raise ValueError('missing instantaneous samples for SHC block')
            sampled = fl[first:stop, :, 4].mean(axis=0)
            if not np.allclose(sampled, b[:, 0, 7], rtol=2e-7, atol=5):
                raise ValueError('SHC and sampled plane flux disagree')
            # Slab storage is estimated from profile block-averaged energies, not endpoints.
            pfirst = np.searchsorted(times, local_end-period+1e-9, side='right')
            pstop = np.searchsorted(times, local_end+1e-9, side='right')
            pt = times[pfirst:pstop]
            if len(pt) < 2:
                raise ValueError('insufficient profile samples for storage slope')
            if any(np.any(pr[pfirst:pstop, l:r, 8] != 0) for l,r in zip(edge_indices, edge_indices[1:])):
                raise ValueError('slab contains bath bins; bath work is not included')
            energies = pr[pfirst:pstop, :, 11]+pr[pfirst:pstop, :, 12]
            slab = np.stack([energies[:, l:r].sum(axis=1) for l,r in zip(edge_indices, edge_indices[1:])], axis=1)
            def slope(t, y):
                t = t-t.mean()
                return (t @ y)/(t @ t)
            conversion = 1.602176634e13/g['cross_section_A2']
            storage = slope(pt, slab)*conversion
            # Cumulative work resets at the start of each independent run segment.
            last = stop-1
            bath = (fl[last, 0, 5:7] - (fl[first-1, 0, 5:7] if first else 0.))*conversion/period
            blocks.append((start, end, band, full, sampled, bath, storage))
        if not np.isclose(blocks[-1][1], offset+times[-1]):
            raise ValueError('missing trailing complete SHC block')
        offset += times[-1]
    # Require the complete SHC windows to tile each batch exactly.
    batches = []
    endmax = blocks[-1][1]
    block_starts = np.asarray([b[0] for b in blocks])
    block_ends = np.asarray([b[1] for b in blocks])
    start = skip
    while start+batch <= endmax+1e-8:
        left = np.searchsorted(block_starts, start-1e-8, side='left')
        right = np.searchsorted(block_ends, start+batch+1e-8, side='right')
        selected = blocks[left:right]
        if not selected or not np.isclose(selected[0][0], start, atol=1e-8) or not np.isclose(selected[-1][1], start+batch, atol=1e-8) or any(not np.isclose(a[1], b[0], atol=1e-8) for a,b in zip(selected, selected[1:])):
            raise ValueError('skip and batch must align to complete SHC blocks')
        weights = np.array([b[1]-b[0] for b in selected]); weights /= weights.sum()
        batches.append(tuple(np.tensordot(weights, np.array([b[i] for b in selected]), axes=1) for i in (2,3,4,5,6)))
        next_start = start+batch
        if next_start <= start:
            raise ValueError('batch cannot advance time')
        start = next_start
    if not batches:
        raise ValueError('no complete batches')
    return geometry, batches


def stats(x):
    x = np.asarray(x)
    return x.mean(axis=0), x.std(axis=0, ddof=1)/np.sqrt(len(x)) if len(x)>1 else np.full(x.shape[1:], np.nan)


def write_csv(path, columns, rows):
    with path.open('x', newline='') as f:
        w = csv.writer(f); w.writerow(columns); w.writerows(rows)


def analyze(run, output, skip, batch, edges, zero=None, minus=None):
    if (zero is None) != (minus is None):
        raise ValueError('zero and minus must be supplied together')
    g, batches = read_run(run, skip, batch, edges)
    comparisons = None
    if zero is not None:
        zg, zb = read_run(zero, skip, batch, edges)
        mg, mb = read_run(minus, skip, batch, edges)
        for other in (zg, mg):
            if not same_geometry(g, other):
                raise ValueError('comparison geometry mismatch')
        if len(batches) != len(zb) or len(batches) != len(mb):
            raise ValueError('comparison batches do not align')
        plus = np.asarray([b[0] for b in batches]); z = np.asarray([b[0] for b in zb]); m = np.asarray([b[0] for b in mb])
        comparisons = (stats((plus-m)/2), stats((plus+m)/2-z))
    out = Path(output); out.mkdir()
    planes = g['sampling_planes_A']
    band = np.array([b[0] for b in batches]); full = np.array([b[1] for b in batches]); sampled = np.array([b[2] for b in batches])
    mean, se = stats(band); dm, ds = stats(band[:, 1:, :]-band[:, :-1, :])
    rows = [(i, planes[i], edges[j], edges[j+1], mean[i,j], se[i,j], len(batches)) for i in range(len(planes)) for j in range(len(edges)-1)]
    if comparisons is not None:
        (om, os), (em, es) = comparisons
        write_csv(out/'comparison.csv', ['plane','z_A','low_THz','high_THz','odd_W_m2','odd_se','even_minus_zero_W_m2','even_se','batches'], [(i,planes[i],edges[j],edges[j+1],om[i,j],os[i,j],em[i,j],es[i,j],len(batches)) for i in range(len(planes)) for j in range(len(edges)-1)])
    write_csv(out/'bands.csv', ['plane','z_A','low_THz','high_THz','mean_W_m2','se_W_m2','batches'], rows)
    rows = [(i, i+1, edges[j], edges[j+1], dm[i,j], ds[i,j], len(batches)) for i in range(len(planes)-1) for j in range(len(edges)-1)]
    write_csv(out/'adjacent.csv', ['left_plane','right_plane','low_THz','high_THz','right_minus_left_W_m2','se_W_m2','batches'], rows)
    fm, fs = stats(full); sm, ss = stats(sampled); cm, cs = stats(full-sampled)
    bm, bs = stats(np.array([b[3] for b in batches])); storage = np.array([b[4] for b in batches]); tm, ts = stats(storage)
    direct_difference = sampled[:, 1:]-sampled[:, :-1]
    qm, qs = stats(direct_difference); rm, rs = stats(storage+direct_difference)
    write_csv(out/'bath.csv', ['bath','system_to_bath_W_m2','se_W_m2','batches'], [(name, bm[i], bs[i], len(batches)) for i,name in enumerate(('source','sink'))])
    write_csv(out/'storage.csv', ['left_plane','right_plane','approx_profile_storage_slope_W_m2','storage_se','right_minus_left_W_m2','difference_se','approx_storage_plus_difference_W_m2','residual_se','batches'], [(i,i+1,tm[i],ts[i],qm[i],qs[i],rm[i],rs[i],len(batches)) for i in range(len(planes)-1)])
    write_csv(out/'closure.csv', ['plane','z_A','grid_W_m2','grid_se','sampled_W_m2','sampled_se','grid_minus_sampled_W_m2','difference_se','batches'], [(i, planes[i], fm[i],fs[i],sm[i],ss[i],cm[i],cs[i],len(batches)) for i in range(len(planes))])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run'); p.add_argument('output'); p.add_argument('--skip-ps', type=float, default=0); p.add_argument('--batch-ps', type=float, required=True); p.add_argument('--edges-thz', type=float, nargs='+', default=EDGES)
    p.add_argument('--zero'); p.add_argument('--minus')
    a=p.parse_args(); analyze(a.run,a.output,a.skip_ps,a.batch_ps,a.edges_thz,a.zero,a.minus)

if __name__ == '__main__':
    main()
