#!/usr/bin/env python3
"""GPU regression: python3 test_nemd_batch_gpu.py /path/to/gpumd."""
from pathlib import Path
import math
import shutil
import subprocess
import sys
import tempfile

from test_nvt_batch_gpu import MODEL, compare_xyz, xyz


def frame(index):
    count = 4 + index
    length = 20 + index
    lines = [str(count), f'Lattice="{length} 0 0 0 {length} 0 0 0 {length}" '
             'pbc="T T T" Properties=species:S:1:pos:R:3:vel:R:3:group:I:1']
    for i in range(count):
        lines.append(f'C {2 + 2 * i} 3 3 0.001 0.002 0.003 {i}')
    return '\n'.join(lines) + '\n'


def run(executable, work, width, bad=None):
    work.mkdir()
    shutil.copyfile(MODEL, work / 'nep.txt')
    (work / 'geometry.in').write_text('invalid shared geometry\n')
    for i in range(2):
        case = work / f'case_{i}'
        case.mkdir()
        (case / 'model.xyz').write_text(frame(i))
        (case / 'geometry.in').write_text(
            f'axis x\nbin_width_A {5 + 2 * i}\ninterfaces 0\n'
            'material_group 0\nbath_groups 0 0 1\n')
    (work / 'run.in').write_text(
        f'nvt_batch {width} . native\npotential nep.txt\nvelocity 300 seed 41\n'
        'time_step 0.1\nfix 2\nensemble nvt_lan 300 300 100\ndump_restart 2 backups_nvt\nrun 2\n'
        'fix 0 2\nensemble heat_lan 300 100 10 0 1\n'
        + (bad if bad is not None else
           'compute 0 1 2 temperature\ninterface_geometry geometry.in interface\n'
           'compute_interface_profile 1 2 no profile.out\n'
           'dump_thermo 1\ndump_xyz 1 trajectory.xyz velocity precision double\n'
           'dump_restart 2 backups\n') + 'run 4\n'
        + ('' if bad is not None else
           'fix 2\nensemble heat_lan 300 100 10 0 1\n'
           'compute 0 1 1 temperature\ninterface_geometry geometry.in g2\n'
           'compute_interface_profile 2 3 yes second.out\n'
           'dump_restart 2 backups_second\nrun 5\n'))
    proc = subprocess.run([str(executable)], cwd=work, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    if bad is not None:
        assert proc.returncode != 0, proc.stdout
        return
    assert proc.returncode == 0, proc.stdout
    return [work / f'case_{i}' for i in range(2)]


def rows(path):
    return [list(map(float, line.split())) for line in path.read_text().splitlines()
            if line.strip() and not line.startswith('#')]


def check(case, index):
    initial = xyz(case / 'model.xyz')[0][1][2]
    for _, atoms in xyz(case / 'trajectory.xyz'):
        fixed = atoms[2]
        assert all(abs(float(a) - float(b)) < 1e-8 for a, b in zip(fixed[1:4], initial[1:4]))
        assert all(float(v) == 0 for v in fixed[4:7]), fixed
    assert (case / 'backups/restart_step_0000000002.xyz').is_file()
    assert (case / 'backups/restart_step_0000000004.xyz').is_file()
    assert (case / 'backups_nvt/restart_step_0000000002.xyz').is_file()
    backup = case / 'backups_nvt/restart_step_0000000002.xyz'
    header = backup.read_text().splitlines()[1]
    properties = header.split('Properties=')[1].split()[0].split(':')
    offset = 0
    for name, kind, count in zip(properties[::3], properties[1::3], properties[2::3]):
        if name == 'vel':
            break
        offset += int(count)
    else:
        raise AssertionError(header)
    fixed = xyz(backup)[0][1][2]
    assert all(abs(float(a) - float(b)) < 1e-8 for a, b in zip(fixed[1:4], initial[1:4]))
    assert all(float(v) == 0 for v in fixed[offset:offset + 3]), fixed
    assert (case / 'backups_second/restart_step_0000000002.xyz').is_file()
    compute = rows(case / 'compute.out')
    assert len(compute) == 7 and all(len(row) == 4 + index + 2 for row in compute), compute
    assert all(math.isnan(row[2]) for row in compute), compute
    assert any(abs(q) > 1e-12 for row in compute for q in row[-2:]), compute
    profile = rows(case / 'profile.out')
    assert profile and all(len(row) == 19 for row in profile), profile
    assert len({int(row[3]) for row in profile}) == (4 if index == 0 else 3)
    second = rows(case / 'second.out')
    assert second and all(row[0] == 4 and row[15] == 2 for row in second), second
    for row in second:
        assert all(math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-6)
                   for a, b in zip(row[-2:], compute[5][-2:])), (row, compute[5])
    for row in profile:
        if row[14] > 0:
            assert math.isclose(row[13], 2 * row[11] / (row[14] * 8.617333262e-5),
                                rel_tol=2e-4, abs_tol=1e-5), row
        q = compute[0 if row[0] == 2 else 1][-2:]
        assert all(math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-6)
                   for a, b in zip(row[-2:], q)), (row, q)
    thermo = rows(case / 'thermo.out')
    energy_change = sum(thermo[-1][1:3]) - sum(thermo[1][1:3])
    bath_change = sum(compute[1][-2:]) - sum(compute[0][-2:])
    assert abs(energy_change + bath_change) < 1e-3, (energy_change, bath_change)


def resume(executable, root, cases):
    root.mkdir()
    shutil.copyfile(MODEL, root / 'nep.txt')
    for i, source in enumerate(cases):
        dest = root / f'case_{i}'
        dest.mkdir()
        shutil.copyfile(source / 'restart.xyz', dest / 'restart.xyz')
    (root / 'run.in').write_text(
        'nvt_batch 2 . restart native\npotential nep.txt\ntime_step 0.1\nfix 2\n'
        'ensemble heat_lan 300 100 10 0 1\ncompute 0 1 2 temperature\n'
        'dump_restart 2 resumed\nrun 2\n')
    proc = subprocess.run([str(executable)], cwd=root, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    assert proc.returncode == 0, proc.stdout
    for i in range(2):
        assert (root / f'case_{i}/resumed/restart_step_0000000002.xyz').is_file()
        assert len(rows(root / f'case_{i}/compute.out')) == 1
    case = root / 'case_0'
    restart = case / 'restart.xyz'
    original = restart.read_text()
    (case / 'model.xyz').write_text(frame(0))
    restart.unlink()
    proc = subprocess.run([str(executable)], cwd=root, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    assert proc.returncode != 0 and 'Missing batch restart' in proc.stdout, proc.stdout
    restart.write_text(frame(0).replace(':vel:R:3', '').replace(' 0.001 0.002 0.003', ''))
    proc = subprocess.run([str(executable)], cwd=root, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    assert proc.returncode != 0 and 'must contain velocities' in proc.stdout, proc.stdout
    restart.write_text(original)


def main():
    if len(sys.argv) != 2:
        raise SystemExit(f'Usage: {sys.argv[0]} /path/to/gpumd')
    executable = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='gpumd_nemd_batch_') as tmp:
        root = Path(tmp)
        reference = run(executable, root / 'width1', 1)
        actual = run(executable, root / 'width2', 2)
        for i, (a, b) in enumerate(zip(reference, actual)):
            check(a, i)
            check(b, i)
            compare_xyz(a / 'trajectory.xyz', b / 'trajectory.xyz', 4, expected_columns=(7,))
            left, right = rows(a / 'compute.out'), rows(b / 'compute.out')
            for x, y in zip(left, right):
                assert all((math.isnan(u) and math.isnan(v)) or math.isclose(u, v, rel_tol=2e-4, abs_tol=2e-5)
                           for u, v in zip(x, y)), (x, y)
        resume(executable, root / 'resume', actual)
        run(executable, root / 'invalid_fix', 2, 'fix 99\n')
        run(executable, root / 'invalid_profile', 2, 'compute_interface_profile 1 2 no profile.out\n')
    print('PASS: nvt_batch NEMD GPU regression')


if __name__ == '__main__':
    main()
