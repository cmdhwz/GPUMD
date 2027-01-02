#!/usr/bin/env python3
"""Combine aligned open-z profile and TTM cell snapshots into CSV."""
import argparse
import csv
import math
import re
import sys
from pathlib import Path

from interface_analysis import FLUX_W_M2_PER_EV_PS_A2, read_profile


def snapshots(path, width):
    result, current, headers = {}, None, []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith('# step '):
            match = re.fullmatch(r'# step (\d+)', line)
            if not match:
                raise ValueError(f'{path}: invalid step header')
            step = int(match.group(1))
            if step in result or (result and step <= max(result)):
                raise ValueError(f'{path}: repeated or non-monotonic snapshot; possible restart')
            current = result[step] = {}
        elif line.startswith('#'):
            if current is not None:
                raise ValueError(f'{path}: unexpected header after snapshots; possible restart')
            headers.append(line)
        else:
            if current is None:
                raise ValueError(f'{path}: row before first step')
            fields = line.split()
            if len(fields) != width or fields[:2] != ['1', '1']:
                raise ValueError(f'{path}: expected 1x1xNz rows')
            try:
                cell = int(fields[2])
                values = tuple(float(x) for x in fields[3:])
            except ValueError as error:
                raise ValueError(f'{path}: invalid row') from error
            if cell < 1 or cell in current or not all(math.isfinite(x) for x in values):
                raise ValueError(f'{path}: duplicate index or non-finite value')
            current[cell] = values
    if not result or next(iter(result)) != 0:
        raise ValueError(f'{path}: step 0 is required')
    return headers, result


def properties(path, nz):
    cells = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        fields = line.split()
        if len(fields) != 7 or fields[:2] != ['1', '1']:
            raise ValueError(f'{path}: expected 1x1xNz properties')
        try:
            cell = int(fields[2])
            values = tuple(float(x) for x in fields[3:])
        except ValueError as error:
            raise ValueError(f'{path}: invalid properties') from error
        if (cell in cells or not 1 <= cell <= nz or
                not all(math.isfinite(x) and x >= 0 for x in values) or values[3] > 1):
            raise ValueError(f'{path}: invalid or duplicate properties')
        cells[cell] = values
    if set(cells) != set(range(1, nz + 1)):
        raise ValueError(f'{path}: incomplete properties')
    return cells


def combine(profile_path, temperature_path, work_path, properties_path):
    profile = read_profile(profile_path)
    meta, frames = profile['metadata'], profile['frames']
    if profile['version'] != 3 or meta['axis'] != 'z' or meta.get('pbc') != '1 1 0':
        raise ValueError('requires shared profile v3 with pbc 1 1 0 and axis z')
    nz = int(meta['bin_count'])
    width, thickness, area = (float(meta[x]) for x in
                              ('bin_width_A', 'box_thickness_A', 'cross_section_A2'))
    dt_ps = float(meta['timestep_fs']) / 1000
    sample = int(meta['sample_interval'])
    interval = sample * int(meta['output_interval_samples'])
    if not math.isclose(width * nz, thickness, rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError('profile bins must match the uniform TTM grid')
    headers, temperature = snapshots(temperature_path, 4)
    work_headers, work = snapshots(work_path, 5)
    if headers.count('# electron temperature snapshots for TTM') != 1 or work_headers != [
            '# columns: ix iy iz cumulative_actual_eV cumulative_grid_eV']:
        raise ValueError('invalid or repeated TTM headers; possible restart')
    if f'# nx 1 ny 1 nz {nz}' not in headers or '# properties_file yes' not in headers:
        raise ValueError('TTM grid or properties_file does not match profile')
    if f'# output_interval {interval} step(s)' not in headers:
        raise ValueError('TTM output interval must equal profile block steps')
    active = [re.fullmatch(r'# active_x 1 1 active_y 1 1 active_z (\d+) (\d+)', h)
              for h in headers]
    active = [m for m in active if m]
    if len(active) != 1:
        raise ValueError('invalid active TTM range')
    lo, hi = map(int, active[0].groups())
    if not 1 <= lo <= hi <= nz:
        raise ValueError('invalid active TTM z range')
    props = properties(properties_path, nz)
    steps = [0] + [frame['step'] for frame in frames]
    if set(temperature) != set(steps) or set(work) != set(steps):
        raise ValueError('profile, temperature, and work snapshots must align exactly')
    cells = set(range(1, nz + 1))
    if any(set(snapshot) != cells for snapshot in list(temperature.values()) + list(work.values())):
        raise ValueError('incomplete TTM snapshot')
    if any(value != (0.0, 0.0) for value in work[0].values()):
        raise ValueError('initial work counters must be zero')
    if any(value[0] < 0 for snap in temperature.values() for value in snap.values()):
        raise ValueError('negative electron temperature')
    output = []
    for block, frame in enumerate(frames):
        start, end = steps[block:block + 2]
        if (end - start != interval or frame['partial'] or
                not math.isclose(frame['time_ps'], end * dt_ps, rel_tol=1e-8, abs_tol=1e-10) or
                not math.isclose(frame['block_start_ps'], (start + sample) * dt_ps,
                                 rel_tol=1e-8, abs_tol=1e-10)):
            raise ValueError('profile blocks, time step, and snapshot times do not align')
        duration = (end - start) * dt_ps
        for row in frame['bins']:
            cell = row['bin_id'] + 1
            a, b = work[start][cell], work[end][cell]
            actual = (b[0] - a[0]) / duration / area * FLUX_W_M2_PER_EV_PS_A2
            grid = (b[1] - a[1]) / duration / area * FLUX_W_M2_PER_EV_PS_A2
            te0, te1 = temperature[start][cell][0], temperature[end][cell][0]
            flux = 0.0
            if cell < nz and lo <= cell <= hi and lo <= cell + 1 <= hi:
                other = temperature[end][cell + 1][0]
                k1, k2 = props[cell][1], props[cell + 1][1]
                if te1 > 0 and other > 0 and k1 > 0 and k2 > 0:
                    flux = 2 * k1 * k2 / (k1 + k2) * (te1 - other) / width * FLUX_W_M2_PER_EV_PS_A2
            output.append((block, start, end, row['bin_id'], row['coordinate_center_A'],
                           te0, te1, row['temperature_K'], actual, grid, actual - grid, flux))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile')
    parser.add_argument('temperature')
    parser.add_argument('work')
    parser.add_argument('properties')
    args = parser.parse_args()
    rows = combine(args.profile, args.temperature, args.work, args.properties)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(('block', 'start_step', 'end_step', 'bin_id', 'center_A',
                     'electron_start_K', 'electron_end_K', 'lattice_mean_K',
                     'actual_ep_W_m2', 'grid_ep_W_m2', 'actual_minus_grid_W_m2',
                     'electron_upper_face_endpoint_W_m2'))
    writer.writerows(rows)


if __name__ == '__main__':
    main()
