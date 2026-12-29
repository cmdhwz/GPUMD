#!/usr/bin/env python3
"""GPU regression: python test_qnep_md_batch_gpu.py GPUMD [--wpe].

Uses compact water fixtures for both charge modes. --wpe additionally checks the
explicit WPE NVE backend and requires a WPE-enabled executable.
"""
import argparse
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

from test_nvt_batch_gpu import compare_thermo, compare_xyz
from test_qnep_hnemd_gpu import MODEL, compact_model, water


def frame(index):
    lines = water().splitlines()
    # Interleave large and small boxes so that width=2 must regroup two waves.
    size = 13.5 if index % 2 == 0 else 12.4
    shear = 0.4 if index >= 2 else 0.0
    lines[1] = lines[1].replace('13.5 0 0 0 13.5 0 0 0 13.5',
                                f'{size} 0 0 {shear} {size} 0 0 0 {size}')
    if index == 2:
        lines = lines[:-3]  # Mixed 81/78 atoms, including odd total lane sizes.
        lines[0] = '78'
    return '\n'.join(lines) + '\n'


def execute(exe, work, lines):
    (work / 'run.in').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    result = subprocess.run([str(exe)], cwd=work, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=600)
    assert result.returncode == 0, (work, result.stdout)
    return result.stdout


def prepare(root, model, count=4):
    root.mkdir()
    shutil.copyfile(model, root / 'nep.txt')
    for i in range(count):
        case = root / f'case_{i}'
        case.mkdir()
        (case / 'model.xyz').write_text(frame(i), encoding='utf-8')


def structures(exe, root, model, width, npt):
    prepare(root, model)
    lines = [f'{"npt" if npt else "nvt"}_batch {width} .', 'potential nep.txt',
             'kspace pppm 0.5', 'velocity 300 seed 41', 'time_step 0.1']
    if npt:
        lines += ['ensemble npt_scr 300 300 100 3 2 1 .3 .2 .1 100 100 100 100 100 100 50',
                  'npt_pressure case_1 3 2 1 .3 .2 .1 -3 -2 -1 -.3 -.2 -.1',
                  'batch_temperature case_2 280 320']
    else:
        lines += ['ensemble nvt_lan 300 300 100', 'batch_temperature case_2 280 320']
    lines += ['dump_thermo 1', 'dump_xyz 1 trajectory.xyz mass velocity force potential virial precision double',
              'run 2']
    if npt:
        lines += ['ensemble nvt_lan 300 300 100', 'batch_temperature case_1 270 330',
                  'dump_thermo 1', 'dump_xyz 1 trajectory.xyz mass velocity force potential virial precision double',
                  'run 2']
    execute(exe, root, lines)


def finite_rows(path):
    rows = [[float(x) for x in line.split()] for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith('#')]
    assert rows and all(math.isfinite(x) for row in rows for x in row), path
    return rows


def nve(exe, root, model, wpe):
    root.mkdir()
    shutil.copyfile(model, root / 'nep.txt')
    (root / 'inputs').mkdir()
    for i in range(2):
        (root / 'inputs' / f'{i}.xyz').write_text(frame(0), encoding='utf-8')
    # Check each engine against its own reference. WPE and GPUMD have distinct electrostatics implementations.
    backends = [(2, ''), (2, ' native')] + ([(1, ' wpe'), (2, ' wpe')] if wpe else [])
    results = []
    for width, backend in backends:
        log = execute(exe, root, [f'nve_batch {width} inputs 300{backend}', 'potential nep.txt',
                                 'kspace pppm 0.5', 'time_step 0.1', 'ensemble nve',
                                 'compute_hac 1 2 1', 'run 4'])
        assert f'nve_batch force backend: {"wpe" if backend == " wpe" else "native"}' in log
        results.append([finite_rows(root / f'hac_file_{i}.out') for i in range(2)])
    for reference, candidate in zip(results[::2], results[1::2]):
        for ref, actual in zip(reference, candidate):
            assert len(ref) == len(actual)
            for a, b in zip(ref, actual):
                assert len(a) == len(b)
                for x, y in zip(a, b):
                    assert math.isclose(x, y, rel_tol=2e-3, abs_tol=1e-7), (x, y)


def nve_mixed(exe, root, model):
    def run(label, indices):
        work = root / label
        work.mkdir(parents=True)
        shutil.copyfile(model, work / 'nep.txt')
        (work / 'inputs').mkdir()
        for i in indices:
            (work / 'inputs' / f'{i}.xyz').write_text(frame(0 if i < 2 else 2), encoding='utf-8')
        log = execute(exe, work, ['nve_batch 3 inputs 300 native', 'potential nep.txt',
                                  'kspace pppm 0.5', 'time_step 0.1', 'ensemble nve',
                                  'compute_hac 1 2 1', 'run 4'])
        diagnostics = (work / 'batch_diagnostics.out').read_text(encoding='utf-8')
        for i in indices:
            assert f'inputs/{i}.xyz -> hac_file_{i}.out' in diagnostics
        return log, [finite_rows(work / f'hac_file_{i}.out') for i in indices]

    log, mixed = run('mixed', [0, 1, 2])
    assert '3 trajectories, 2 batches' in log, log
    _, same = run('same', [0, 1])
    _, other = run('other', [2])
    for ref, actual in zip(same + other, mixed):
        assert len(ref) == len(actual)
        for left, right in zip(ref, actual):
            assert len(left) == len(right)
            for x, y in zip(left, right):
                assert math.isclose(x, y, rel_tol=2e-3, abs_tol=1e-7), (x, y)


def hnemd(exe, root, model):
    prepare(root, model, 2)
    (root / 'case_1' / 'model.xyz').write_text(frame(2), encoding='utf-8')
    log = execute(exe, root, ['hnemd_batch 2 . native', 'potential nep.txt', 'kspace pppm 0.5',
                              'velocity 300 seed 41', 'time_step 0.1',
                              'ensemble nvt_lan 300 300 100', 'run 2',
                              'ensemble nvt_nhc 300 300 100',
                              'compute_hnemd 1 0.0001 0 0', 'run 4'])
    assert [line for line in log.splitlines() if 'equilibrated structures' in line] == [
        'hnemd_batch: 1 equilibrated structures, 3 driven trajectories; force backend: native.'] * 2
    for i in range(2):
        for axis in 'xyz':
            finite_rows(root / f'case_{i}' / f'kappa_{axis}.out')


def check_single_channels(exe, root, mode):
    for n_max in (4, 6, 8):
        work = root / f'single_{mode}_{n_max}'
        work.mkdir()
        model = work / 'nep.txt'
        if n_max == 4:
            shutil.copyfile(MODEL, model)
        else:
            compact_model(model, n_max)
        model.write_text(model.read_text().replace('nep4_charge1', f'nep4_charge{mode}', 1))
        (work / 'model.xyz').write_text(water(), encoding='utf-8')
        dump = 'dump_xyz 1 {}.xyz mass velocity force potential virial precision double'
        execute(exe, work, ['potential nep.txt', 'kspace pppm 0.5', 'time_step 0.1',
                            'ensemble nvt_nhc 300 300 100', dump.format('nvt'), 'run 2',
                            'ensemble nve', dump.format('nve'), 'run 2'])
        if n_max == 4:
            reference = work
        else:
            for stage in ('nvt.xyz', 'nve.xyz'):
                compare_xyz(reference / stage, work / stage, 2, rel_tol=5e-4, abs_tol=1e-4)


def check_nine_channels(exe, root, mode):
    # The original five-channel model uses the general kernels for the same potential.
    model = root / 'nine.txt'
    compact_model(model, n_max=8)
    for name, source in [('general', MODEL), ('nine', model)]:
        work = root / f'{mode}_{name}'
        prepare(work, source)
        path = work / 'nep.txt'
        path.write_text(path.read_text().replace('nep4_charge1', f'nep4_charge{mode}', 1))
        dump = 'dump_xyz 2 {}.xyz mass velocity force potential virial precision double'
        execute(exe, work, ['nvt_batch 2 . native', 'potential nep.txt', 'kspace pppm 0.5',
                            'velocity 300 seed 41', 'time_step 0.1', 'ensemble nvt_lan 300 300 100',
                            dump.format('nvt'), 'run 2', 'ensemble nve', dump.format('nve'), 'run 2'])
    for i in range(4):
        for stage in ('nvt', 'nve'):
            path = Path(f'case_{i}/{stage}.xyz')
            compare_xyz(root / f'{mode}_general' / path, root / f'{mode}_nine' / path, 1,
                        rel_tol=5e-4, abs_tol=1e-4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--wpe', action='store_true')
    args = parser.parse_args()
    exe = args.executable.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='gpumd_qnep_md_') as tmp:
        root = Path(tmp)
        model = root / 'compact.txt'
        compact_model(model)
        original = model.read_text(encoding='utf-8')
        for mode in (1, 2):
            if not args.wpe:
                check_single_channels(exe, root, mode)
            check_nine_channels(exe, root, mode)
            model.write_text(original.replace('nep4_charge1', f'nep4_charge{mode}', 1), encoding='utf-8')
            for npt in (False, True):
                reference, actual = root / f'{mode}_{npt}_one', root / f'{mode}_{npt}_grouped'
                structures(exe, reference, model, 1, npt)
                structures(exe, actual, model, 2, npt)
                for i in range(4):
                    a, b = reference / f'case_{i}', actual / f'case_{i}'
                    compare_xyz(a / 'trajectory.xyz', b / 'trajectory.xyz', 4 if npt else 2,
                                rel_tol=5e-4, abs_tol=1e-4)
                    compare_thermo(a / 'thermo.out', b / 'thermo.out', steps=4 if npt else 2,
                                   rel_tol=5e-4, abs_tol=1e-4)
            nve(exe, root / f'{mode}_nve', model, args.wpe)
            nve_mixed(exe, root / f'{mode}_nve_mixed', model)
            hnemd(exe, root / f'{mode}_hnemd', model)
    print('qNEP MD batch GPU regression passed')


if __name__ == '__main__':
    main()
