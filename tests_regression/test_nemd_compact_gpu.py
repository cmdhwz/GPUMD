#!/usr/bin/env python3
"""GPU regression: python3 test_nemd_compact_gpu.py /path/to/gpumd."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from test_nemd_spectra_gpu import MODEL, frame, rows
from test_nemd_batch_gpu import frame as fixed_frame

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from nemd_compact import read


def run(executable, work, compact='', bad=False, dense=False):
    work.mkdir()
    shutil.copyfile(MODEL, work / 'nep.txt')
    for i in range(2):
        case = work / f'case_{i}'
        case.mkdir()
        (case / 'model.xyz').write_text(frame(i))
        (case / 'geometry.in').write_text(
            f'axis x\nbin_width_A 5\ninterfaces 1 {6 + i * 0.5}\n'
            'material_group 0\nbath_groups 0 0 1\n')
    (work / 'run.in').write_text(
        'nvt_batch 2 . native\npotential nep.txt\nvelocity 300 seed 41\n'
        f'time_step {0.02 if dense else 1}\nfix 2\nensemble nvt_lan 300 300 100\nrun 2\n'
        'fix 2\nensemble heat_lan 300 100 10 0 1\n' + compact +
        'compute 0 1 1 temperature\ninterface_geometry geometry.in geo\n'
        + ('compute_interface_profile 2 2 no profile.bin\nrun 135\n' if dense else
           'compute_interface_profile 1 4 no profile.bin\n'
           'compute_interface_dos 1 2 4 33 1000 0 2 -1 dos\n'
           'compute_interface_dos 2 1 2 33 1000 1 4 -1 dos_slow\n'
           'compute_interface_shc 1 2 4 33 1000 0.5 shc\n'
           'dump_restart 14\nrun 14\n'))
    proc = subprocess.run([str(executable)], cwd=work, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    assert (proc.returncode != 0) == bad, proc.stdout
    return [work / f'case_{i}' for i in range(2)]


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=3e-4, atol=3e-5, equal_nan=True)


def check(legacy, compact):
    assert (legacy / 'restart.xyz').read_bytes() == (compact / 'restart.xyz').read_bytes()
    compute = rows(legacy / 'compute.out')
    profile = read(compact / 'profile.bin')
    text_profile = rows(legacy / 'profile.bin')
    bins = profile['metadata']['bins']
    assert [r['sample_count'] for r in profile['records']] == [4, 4, 4, 2]
    for i, record in enumerate(profile['records']):
        block = text_profile[i * bins:(i + 1) * bins]
        assert len(block) == bins
        close([record['step'], record['end_ps'], record['block_start_ps'],
               record['sample_count'], record['bath_source_eV'], record['bath_sink_eV']],
              [block[0][0], block[0][1], block[0][2], block[0][15], block[0][17], block[0][18]])
        close(record['temperature_K'], [r[13] for r in block])
        close([record['bath_source_eV'], record['bath_sink_eV']], compute[record['step'] - 1][-2:])

    dos = read(compact / 'dos_vacf.bin')
    shc = read(compact / 'shc_shc.bin')
    for data in (dos, shc):
        assert [r['count'] for r in data['records']] == [2, 1, 0]
        assert data['complete'] and data['total_blocks'] == 3
    dos_text = rows(legacy / 'dos_vdos.out')
    vacf_text = rows(legacy / 'dos_vacf.out')
    for channel in range(dos['metadata']['channels']):
        bin_id, direction = channel // 3, 'xyz'[channel % 3]
        for omega in range(33):
            vals = [r[-1] for r in dos_text if r[5] == bin_id and r[7] == direction
                    and np.isclose(r[8], omega * 1000 / 32)]
            assert len(vals) == 3
            close(dos['records'][-1]['spectrum'][channel, omega], np.mean(vals))
        for lag in range(2):
            vals = [r[-2] for r in vacf_text if r[5] == bin_id and r[7] == direction and r[8] == lag]
            assert len(vals) == 3
            close([dos['records'][0]['correlation'][channel, lag], dos['records'][1]['correlation'][channel, lag]],
                  [np.mean(vals[:2]), vals[2]])
    slow = read(compact / 'dos_slow_vacf.bin')
    slow_vacf = rows(legacy / 'dos_slow_vacf.out')
    slow_vdos = rows(legacy / 'dos_slow_vdos.out')
    assert [r['count'] for r in slow['records']] == [2, 1, 0]
    assert slow['complete'] and slow['total_blocks'] == 3
    assert slow['metadata']['Nc'] == 1 and slow['metadata']['bin_lo'] == 1
    assert np.isnan(slow['records'][-1]['spectrum'][3:]).all()
    for channel in range(slow['metadata']['channels']):
        bin_id, direction = 1 + channel // 3, 'xyz'[channel % 3]
        values = [r[-2] for r in slow_vacf if r[5] == bin_id and r[7] == direction and r[8] == 0]
        assert len(values) == 3
        close([slow['records'][0]['correlation'][channel, 0], slow['records'][1]['correlation'][channel, 0]],
              [np.mean(values[:2]), values[2]])
        for omega in range(33):
            values = [r[-1] for r in slow_vdos if r[5] == bin_id and r[7] == direction
                      and np.isclose(r[8], omega * 1000 / 32)]
            assert len(values) == 3
            close(slow['records'][-1]['spectrum'][channel, omega], np.mean(values))
    shc_text = rows(legacy / 'shc_shc.out')
    corr_text = rows(legacy / 'shc_shc_correlation.out')
    for plane in range(shc['metadata']['channels']):
        final = [r for r in shc_text if r[0] == 2 and r[8] == plane]
        assert len(final) == 33
        close(shc['records'][-1]['spectrum'][plane], [r[16] for r in final])
        for index, lag in enumerate((0, 1, -1)):
            vals = [r[4] for r in corr_text if r[1] == plane and r[2] == lag]
            assert len(vals) == 3
            close([shc['records'][0]['correlation'][plane, index], shc['records'][1]['correlation'][plane, index]],
                  [np.mean(vals[:2]), vals[2]])
    blocks = rows(legacy / 'shc_shc_blocks.out')
    for rec, start_block, end_block, step in zip(shc['records'][:2], (0, 2), (1, 2), (8, 12)):
        start = next(r for r in blocks if r[0] == start_block)
        end = next(r for r in blocks if r[0] == end_block)
        close([rec['start_ps'], rec['end_ps']], [start[1], end[2]])
        close([rec['bath_source_eV'], rec['bath_sink_eV']], compute[step - 1][-2:])
    for rec, start_block, end_block in zip(dos['records'][:2], (0, 2), (1, 2)):
        start = next(r for r in vacf_text if r[0] == start_block)
        end = next(r for r in vacf_text if r[0] == end_block)
        close([rec['start_ps'], rec['end_ps']], [start[1], end[2]])
        assert np.isnan([rec['bath_source_eV'], rec['bath_sink_eV']]).all()

    damaged = compact / 'truncated.bin'
    payload = (compact / 'shc_shc.bin').read_bytes()
    damaged.write_bytes(payload[:-1])
    try:
        read(damaged)
    except ValueError:
        pass
    else:
        raise AssertionError('truncated record accepted')



def check_dense(legacy, compact):
    assert (legacy / 'compute.out').read_bytes() == (compact / 'compute.out').read_bytes()
    compute = rows(legacy / 'compute.out')
    assert len(compute) == 135
    profile = read(compact / 'profile.bin')
    text_profile = rows(legacy / 'profile.bin')
    bins = profile['metadata']['bins']
    records = profile['records']
    assert len(records) == 34 and len(text_profile) == 34 * bins
    assert [r['sample_count'] for r in records] == [2] * 33 + [1]
    assert [r['step'] for r in records] == list(range(4, 133, 4)) + [134]
    for index, record in enumerate(records):
        block = text_profile[index * bins:(index + 1) * bins]
        assert all(row[0] == record['step'] and row[15] == record['sample_count']
                   for row in block)
        close([record['end_ps'], record['block_start_ps'], record['bath_source_eV'],
               record['bath_sink_eV']], [block[0][1], block[0][2], block[0][17], block[0][18]])
        close(record['temperature_K'], [row[13] for row in block])
        for row in block:
            close(row[17:19], compute[record['step'] - 1][-2:])
    close(compute[-1][-2:], rows(compact / 'compute.out')[-1][-2:])


def run_grouped_shc(executable, work, compact=False):
    work.mkdir()
    shutil.copyfile(MODEL, work / 'nep.txt')
    for lane in range(3):
        case = work / f'case_{lane}'
        case.mkdir()
        if lane < 2:
            model = frame(lane)
        else:
            positions = [(5.2 + 1.5 * x, 3 + 1.5 * y, 3 + 1.5 * z)
                         for x in range(4) for y in range(4) for z in range(3)]
            model = ('48\nLattice="36 0 0 0 36 0 0 0 36" pbc="T T T" '
                     'Properties=species:S:1:pos:R:3:group:I:1\n' +
                     ''.join(f'C {x} {y} {z} {i if i < 3 else 3}\n'
                             for i, (x, y, z) in enumerate(positions)))
        (case / 'model.xyz').write_text(model)
        planes = ('6', '6 8', '6 7 8')[lane]
        (case / 'geometry.in').write_text(
            f'axis x\nbin_width_A 5\ninterfaces 1 6\nsampling_planes {lane + 1} {planes}\n'
            'material_group 0\nbath_groups 0 0 1\n')
    (work / 'run.in').write_text(
        'nvt_batch 3 . native\npotential nep.txt\nvelocity 300 seed 41\n'
        'time_step 0.1\nfix 2\nensemble nvt_lan 300 300 100\nrun 2\n'
        'fix 2\nensemble heat_lan 300 100 10 0 1\n' +
        ('nemd_output compact 2\n' if compact else '') +
        'compute 0 1 1 temperature\ninterface_geometry geometry.in geo\n'
        'compute_interface_shc 2 5 13 33 1000 0.5 shc\nrun 80\n')
    proc = subprocess.run([str(executable)], cwd=work, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    assert proc.returncode == 0, proc.stdout
    return [work / f'case_{lane}' for lane in range(3)]


def check_grouped_shc(legacy, compact, planes):
    shc = read(compact / 'shc_shc.bin')
    assert shc['metadata']['channels'] == planes
    assert shc['metadata']['Nc'] == 5
    assert [r['count'] for r in shc['records']] == [2, 1, 0]
    assert shc['complete'] and shc['total_blocks'] == 3
    correlation = rows(legacy / 'shc_shc_correlation.out')
    spectrum = rows(legacy / 'shc_shc.out')
    compute = rows(legacy / 'compute.out')
    blocks = rows(legacy / 'shc_shc_blocks.out')
    for plane in range(planes):
        for index, lag in enumerate((0, 1, -1, 2, -2, 3, -3, 4, -4)):
            values = [r[4] for r in correlation if r[1] == plane and r[2] == lag]
            assert len(values) == 3
            close([shc['records'][0]['correlation'][plane, index],
                   shc['records'][1]['correlation'][plane, index]],
                  [np.mean(values[:2]), values[2]])
        final = [r for r in spectrum if r[0] == 2 and r[8] == plane]
        assert len(final) == 33
        close(shc['records'][-1]['spectrum'][plane], [r[16] for r in final])
    for record, first, last, step in zip(shc['records'][:2], (0, 2), (1, 2), (52, 78)):
        start = next(r for r in blocks if r[0] == first)
        end = next(r for r in blocks if r[0] == last)
        close([record['start_ps'], record['end_ps']], [start[1], end[2]])
        close([record['bath_source_eV'], record['bath_sink_eV']], compute[step - 1][-2:])


def run_fixed_thermo(executable, work, compact):
    work.mkdir()
    shutil.copyfile(MODEL, work / 'nep.txt')
    for lane in range(2):
        case = work / f'case_{lane}'
        case.mkdir()
        (case / 'model.xyz').write_text(fixed_frame(lane))
        (case / 'geometry.in').write_text('axis x\nbin_width_A 5\ninterfaces 0\nmaterial_group 0\nbath_groups 0 0 1\n')
    (work / 'run.in').write_text(
        'nvt_batch 2 . native\npotential nep.txt\nvelocity 300 seed 41\n'
        'time_step 0.1\nfix 2\nensemble nvt_lan 300 300 100\nrun 2\n'
        'fix 0 2\nensemble heat_lan 300 100 10 0 1\n' +
        ('nemd_output compact 2\ninterface_geometry geometry.in geo\ncompute_interface_profile 1 4 no profile.bin\n' if compact else '') +
        'dump_thermo 1\n' +
        ('' if compact else 'dump_xyz 1 traj.xyz velocity precision double\n') +
        'run 8\n')
    proc = subprocess.run([str(executable)], cwd=work, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    assert proc.returncode == 0, proc.stdout
    return [work / f'case_{lane}' for lane in range(2)]


def check_fixed_thermo(legacy, compact):
    reference = np.asarray(rows(legacy / 'thermo.out'), dtype=float)
    actual = np.asarray(rows(compact / 'thermo.out'), dtype=float)
    assert reference.shape == actual.shape and reference.shape[0] == 8
    assert reference.shape[1] >= 9
    # Columns include temperature, kinetic energy, potential energy and stresses.
    close(reference, actual)

def main():
    if len(sys.argv) != 2:
        raise SystemExit(f'Usage: {sys.argv[0]} /path/to/gpumd')
    executable = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='gpumd_nemd_compact_') as tmp:
        root = Path(tmp)
        legacy = run(executable, root / 'legacy')
        compact = run(executable, root / 'compact', 'nemd_output compact 2\n')
        for a, b in zip(legacy, compact):
            check(a, b)
        dense_legacy = run(executable, root / 'dense_legacy', dense=True)
        dense_compact = run(executable, root / 'dense_compact', 'nemd_output compact 2\n', dense=True)
        for a, b in zip(dense_legacy, dense_compact):
            check_dense(a, b)
        grouped_legacy = run_grouped_shc(executable, root / 'grouped_legacy')
        grouped_compact = run_grouped_shc(executable, root / 'grouped_compact', compact=True)
        for lane, (a, b) in enumerate(zip(grouped_legacy, grouped_compact)):
            check_grouped_shc(a, b, lane + 1)
        thermo_legacy = run_fixed_thermo(executable, root / 'thermo_legacy', compact=False)
        thermo_compact = run_fixed_thermo(executable, root / 'thermo_compact', compact=True)
        for a, b in zip(thermo_legacy, thermo_compact):
            check_fixed_thermo(a, b)
        run(executable, root / 'bad_merge', 'nemd_output compact 0\n', bad=True)
        run(executable, root / 'duplicate', 'nemd_output compact 2\nnemd_output compact 2\n', bad=True)
    print('PASS: nvt_batch compact NEMD GPU regression')


if __name__ == '__main__':
    main()
