#!/usr/bin/env python3
"""Run: python3 test_qnep_pimd_batch_gpu.py /path/to/gpumd [--wpe]."""
import argparse
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

from test_nvt_batch_gpu import compare_thermo, compare_xyz
from test_qnep_hnemd_gpu import compact_model
from test_qnep_md_batch_gpu import execute, frame


def run(exe, root, model, width, pressure=False, wpe=False, method="pppm 0.5",
        dense=False, beads=False, small=False, expect_growth=False, force_batch=0, dynamics=None,
        heterogeneous=False, cdf=False):
    root.mkdir()
    shutil.copyfile(model, root / "nep.txt")
    for i in range(2):
        case = root / f"case_{i}"
        case.mkdir()
        structure = frame(1 if wpe or small else i + 1)
        if small:
            structure = structure.replace('12.4', '7.8', 3)
            assert structure.splitlines()[1].count('7.8') == 3
            if heterogeneous and i == 1:
                structure = structure.replace('7.8', '7.9', 1)
        if wpe and i == 1:
            structure = structure.replace('1.000000 1.000000 1.000000', '1.010000 1.000000 1.000000', 1)
        (case / "model.xyz").write_text(structure, encoding="utf-8")
    lines = [f'pimd_batch {width} .{" wpe" if wpe else ""}', 'potential nep.txt',
             f'kspace {method}', 'seed 113', 'pimd_beads case_1 4', 'time_step 0.1',
             'ensemble pimd_scr 2 300 300 100 0 0 0 0 0 0 1 1 1 .1 .1 .1 100 100 100 50 50 50 1000' if pressure else
             'ensemble pimd 2 300 300 100', f'dump_thermo {1 if dense else 2}',
             'dump_xyz 2 trajectory.xyz mass velocity force potential virial precision double',
             'dump_pimd_restart 2 backups' + (' cdf' if cdf else '')]
    if force_batch:
        lines.insert(2, f'pimd_force_batch {force_batch}')
    if beads:
        lines.append('dump_beads 4 1 1')
    lines.append('run 4')
    if dynamics:
        lines.extend([f'ensemble {dynamics} 2', 'dump_thermo 2',
                      'dump_xyz 2 trajectory.xyz mass velocity force potential virial precision double',
                      'dump_beads 4 1 1', 'dump_pimd_restart 2 backups', 'run 4'])
    log = execute(exe, root, lines)
    assert ('WPE qNEP shared PIMD queue' if wpe else 'native qNEP batch') in log
    if model.name == 'model54.txt' and not wpe:
        assert 'PIMD qNEP 54-dimensional compact model enabled' in log
    if expect_growth:
        assert log.count('Small-box neighbor storage') >= 2, log
    return lines


def compare(a, b):
    for i in range(2):
        left, right = a / f'case_{i}', b / f'case_{i}'
        compare_thermo(left / 'thermo.out', right / 'thermo.out', steps=2,
                       rel_tol=2e-3, abs_tol=2e-4)
        compare_xyz(left / 'trajectory.xyz', right / 'trajectory.xyz', 2,
                    rel_tol=2e-3, abs_tol=2e-4)


def compare_pressure_sampling(sparse, dense):
    for i in range(2):
        def rows(path):
            return [[float(x) for x in line.split()] for line in path.read_text().splitlines()
                    if line.strip() and not line.lstrip().startswith('#')]
        a = rows(sparse / f'case_{i}' / 'thermo.out')
        b = rows(dense / f'case_{i}' / 'thermo.out')
        assert len(a) == 2 and len(b) == 4
        for left, right in zip(a, b[1::2]):
            assert len(left) == len(right) and all(
                math.isclose(x, y, rel_tol=2e-3, abs_tol=2e-4) for x, y in zip(left, right))
        compare_xyz(sparse / f'case_{i}' / 'trajectory.xyz', dense / f'case_{i}' / 'trajectory.xyz', 2,
                    rel_tol=2e-3, abs_tol=2e-4)


def replay_bead(exe, batch, directory):
    bead = batch / 'case_1' / 'beads_dump_3.xyz'
    lines = bead.read_text().splitlines()
    count = int(lines[0])
    final = lines[-(count + 2):]
    expected = [[float(x) for x in row.split()[-3:]] for row in final[2:]]
    directory.mkdir()
    shutil.copyfile(batch / 'nep.txt', directory / 'nep.txt')
    (directory / 'model.xyz').write_text('\n'.join(final) + '\n', encoding='utf-8')
    execute(exe, directory, ['potential nep.txt', 'kspace pppm 0.5', 'time_step 1e-9',
                             'ensemble nve', 'dump_xyz 1 result.xyz force precision double', 'run 1'])
    result = (directory / 'result.xyz').read_text().splitlines()
    assert int(result[0]) == count and len(result) == count + 2
    for row, reference in zip(result[2:], expected):
        actual = [float(x) for x in row.split()[-3:]]
        assert all(math.isclose(x, y, rel_tol=5e-4, abs_tol=1e-4)
                   for x, y in zip(actual, reference)), (actual, reference)


def continuation(exe, source, destination, lines):
    destination.mkdir()
    shutil.copyfile(source / 'nep.txt', destination / 'nep.txt')
    for i in range(2):
        old, new = source / f'case_{i}', destination / f'case_{i}'
        new.mkdir()
        shutil.copyfile(old / 'model.xyz', new / 'model.xyz')
        backups = sorted((old / 'backups').glob('*'))
        assert len(backups) >= 2, backups
        shutil.copyfile(backups[0], new / 'restart_beads.xyz')
    resumed = lines[:1] + ['read_pimd_restart restart_beads.xyz continue'] + lines[1:]
    rejected = destination.parent / (destination.name + '_bad_kspace')
    shutil.copytree(destination, rejected)
    (rejected / 'run.in').write_text('\n'.join('kspace ewald' if line.startswith('kspace ') else line
                                              for line in resumed) + '\n', encoding='utf-8')
    result = subprocess.run([str(exe)], cwd=rejected, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=600)
    assert result.returncode != 0 and 'matching run protocol' in result.stdout, result.stdout
    execute(exe, destination, resumed)
    for i in range(2):
        def rows(path):
            return [[float(x) for x in line.split()] for line in path.read_text().splitlines()
                    if line.strip() and not line.startswith('#')]
        expected = rows(source / f'case_{i}' / 'thermo.out')[-1:]
        actual = rows(destination / f'case_{i}' / 'thermo.out')
        assert len(actual) == len(expected) == 1
        for a, b in zip(expected, actual):
            assert len(a) == len(b) and all(math.isclose(x, y, rel_tol=2e-3, abs_tol=2e-4)
                                             for x, y in zip(a, b))


def dynamics_check(exe, root, model, mode, wpe):
    name = f'{mode}_{"wpe" if wpe else "native"}'
    one, grouped = root / (name + '_one'), root / (name + '_group')
    lines = run(exe, one, model, 1, wpe=wpe, beads=True, dynamics=mode)
    run(exe, grouped, model, 2, wpe=wpe, beads=True, dynamics=mode)
    for i in range(2):
        a, b = one / f'case_{i}', grouped / f'case_{i}'
        compare_thermo(a / 'thermo.out', b / 'thermo.out', steps=4, rel_tol=2e-3, abs_tol=2e-4)
        for bead in range(2 if i == 0 else 4):
            compare_xyz(a / f'beads_dump_{bead}.xyz', b / f'beads_dump_{bead}.xyz', 2,
                        rel_tol=2e-3, abs_tol=2e-4, expected_columns=(10,))
    resume = root / (name + '_resume')
    resume.mkdir()
    shutil.copyfile(grouped / 'nep.txt', resume / 'nep.txt')
    for i in range(2):
        d = resume / f'case_{i}'
        d.mkdir()
        shutil.copyfile(grouped / d.name / 'model.xyz', d / 'model.xyz')
        shutil.copyfile(grouped / d.name / 'backups/restart_beads_step_0000000006.xyz',
                        d / 'restart_beads.xyz')
    execute(exe, resume, lines[:1] + ['read_pimd_restart restart_beads.xyz continue'] + lines[1:])
    for i in range(2):
        a, b = grouped / f'case_{i}', resume / f'case_{i}'
        compare_xyz(a / 'restart_beads.xyz', b / 'restart_beads.xyz', 3 if i == 0 else 5,
                    rel_tol=2e-3, abs_tol=2e-4, expected_columns=(8,))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--wpe', action='store_true')
    args = parser.parse_args()
    exe = args.executable.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='gpumd_qnep_pimd_') as tmp:
        root = Path(tmp)
        model = root / 'model.txt'
        compact_model(model)
        original = model.read_text(encoding='utf-8')
        for mode in (1, 2):
            model.write_text(original.replace('nep4_charge1', f'nep4_charge{mode}', 1), encoding='utf-8')
            for pressure, method in ((False, 'pppm 0.5'), (True, 'pppm 0.5'), (False, 'ewald')):
                label = f'{mode}_{pressure}_{method.split()[0]}'
                one, grouped = root / (label + '_one'), root / (label + '_group')
                lines = run(exe, one, model, 1, pressure, method=method)
                run(exe, grouped, model, 2, pressure, method=method,
                    beads=mode == 2 and not pressure and method == 'pppm 0.5')
                compare(one, grouped)
                if mode == 2 and not pressure and method == 'pppm 0.5':
                    replay_bead(exe, grouped, root / 'q2_bead_replay')
                if pressure:
                    continuation(exe, one, root / (label + '_resume'), lines)
                    dense = root / (label + '_dense')
                    run(exe, dense, model, 2, pressure, method=method, dense=True)
                    compare_pressure_sampling(grouped, dense)
            if mode == 1:
                reference, remainder = root / 'q1_micro_reference', root / 'q1_micro_remainder'
                run(exe, reference, model, 2, small=True)
                run(exe, remainder, model, 2, small=True, force_batch=4)
                compare(reference, remainder)
            if args.wpe:
                one, grouped = root / f'{mode}_wpe_one', root / f'{mode}_wpe_group'
                run(exe, one, model, 1, wpe=True)
                run(exe, grouped, model, 2, wpe=True)
                compare(one, grouped)
        normal = root / 'q2_small_normal'
        low = root / 'q2_small_low'
        limited = root / 'q2_low_hints.txt'
        text = model.read_text(encoding='utf-8')
        assert 'cutoff 4 4 39 39' in text
        limited.write_text(text.replace('cutoff 4 4 39 39', 'cutoff 4 4 2 2', 1), encoding='utf-8')
        run(exe, normal, model, 2, small=True)
        # Identical cells preallocate the full image bound. Only mixed cells grow on overflow.
        mixed = root / 'q2_small_mixed'
        run(exe, mixed, model, 2, small=True, heterogeneous=True)
        run(exe, low, limited, 2, small=True, heterogeneous=True, expect_growth=True)
        compare(mixed, low)
        micro = root / 'q2_small_micro'
        lines = run(exe, micro, model, 2, small=True, force_batch=2)
        compare(normal, micro)
        continuation(exe, micro, root / 'q2_small_micro_resume', lines)
        remainder = root / 'q2_small_remainder'
        run(exe, remainder, model, 2, small=True, force_batch=4)
        compare(normal, remainder)
        model54 = root / 'model54.txt'
        compact_model(model54, n_max=8)
        model54.write_text(model54.read_text().replace('nep4_charge1', 'nep4_charge2', 1))
        one54, grouped54 = root / 'q54_one', root / 'q54_group'
        run(exe, one54, model54, 1)
        run(exe, grouped54, model54, 2, beads=True)
        compare(one54, grouped54)
        replay_bead(exe, grouped54, root / 'q54_bead_replay')
        compare(root / '2_False_pppm_group', grouped54)
        for suffix, options in [('pressure', {'pressure': True}), ('small', {'small': True})]:
            reference, grouped_case = root / f'q54_{suffix}_one', root / f'q54_{suffix}_group'
            run(exe, reference, model54, 1, **options)
            run(exe, grouped_case, model54, 2, **options)
            compare(reference, grouped_case)
        for mode in ('rpmd', 'trpmd'):
            dynamics_check(exe, root, model54, mode, False)
            if args.wpe:
                dynamics_check(exe, root, model54, mode, True)
    print('qNEP PIMD batch GPU regression passed')


if __name__ == '__main__':
    main()
