#!/usr/bin/env python3
"""Run: python -B test_pimd_slots_npt_gpu.py /absolute/baseline /absolute/new."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from test_nvt_batch_gpu import xyz
from test_qnep_hnemd_gpu import compact_model, water


def execute(exe, path, commands, bead_batch=None):
    (path / 'run.in').write_text('\n'.join(commands) + '\n')
    env = os.environ.copy()
    if bead_batch is not None:
        env['GPUMD_PIMD_BEAD_BATCH'] = str(bead_batch)
    result = subprocess.run([str(exe)], cwd=path, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    (path / 'run.log').write_text(result.stdout, encoding='utf-8')
    assert result.returncode == 0, (path, result.stdout[-4000:])
    return result.stdout


def compare_values(label, a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape and a.size and np.isfinite(a).all() and np.isfinite(b).all(), label
    print(label, 'max abs difference', np.max(np.abs(a - b)), flush=True)
    np.testing.assert_allclose(a, b, rtol=2e-3, atol=2e-4, err_msg=label)


def compare_case(label, a, b):
    def thermo(path):
        return np.loadtxt(path / 'thermo.out', comments='#', ndmin=2)
    ta, tb = thermo(a), thermo(b)
    assert len(ta) == len(tb) == 6
    compare_values(label + ' thermo', ta, tb)
    left, right = xyz(a / 'trajectory.xyz'), xyz(b / 'trajectory.xyz')
    assert len(left) == len(right) == 6
    for frame, ((cell_a, rows_a), (cell_b, rows_b)) in enumerate(zip(left, right)):
        assert len(rows_a) == len(rows_b) and [r[0] for r in rows_a] == [r[0] for r in rows_b]
        compare_values(f'{label} frame {frame} cell', cell_a, cell_b)
        assert all(len(r) == 7 for r in rows_a + rows_b)
        compare_values(f'{label} frame {frame} positions',
                       [r[1:4] for r in rows_a], [r[1:4] for r in rows_b])
        compare_values(f'{label} frame {frame} forces',
                       [r[4:7] for r in rows_a], [r[4:7] for r in rows_b])


def npt(exe, root, model, width, mixed):
    root.mkdir()
    shutil.copyfile(model, root / 'nep.txt')
    for i in range(width):
        case = root / f'case_{i:02}'
        case.mkdir()
        lines = water().splitlines()
        if mixed and i == 1:
            lines[1] = lines[1].replace('13.5 0 0 0 13.5 0 0 0 13.5',
                                        '20.0 0 0 0 20.0 0 0 0 20.0')
            lines = lines[:-3]
            lines[0] = '78'
        (case / 'model.xyz').write_text('\n'.join(lines) + '\n')
    log = execute(exe, root, [f'npt_batch {width} .', 'potential nep.txt', 'kspace pppm 0.5',
                              'velocity 300 seed 41', 'time_step 0.1',
                              'ensemble npt_scr 300 300 100 1 100 1000',
                              'dump_thermo 1', 'dump_xyz 1 trajectory.xyz force precision double', 'run 6'])
    if mixed:
        meshes = set(re.findall(r'mesh(?: group \(\d+ trajectories\): mesh)?: (\d+ x \d+ x \d+)', log))
        # Accept both single-mesh and heterogeneous-group diagnostics.
        meshes.update(re.findall(r'group \(\d+ trajectories\): mesh (\d+ x \d+ x \d+)', log))
        assert len(meshes) >= 2, log


def ring(exe, root, model, checkpoint, bead_batch, structure, beads):
    root.mkdir()
    shutil.copyfile(model, root / 'nep.txt')
    (root / 'model.xyz').write_text(structure)
    shutil.copyfile(checkpoint, root / 'initial.xyz')
    return execute(exe, root, ['potential nep.txt', 'kspace pppm 0.5', 'time_step 0.1',
                        'read_pimd_restart initial.xyz', f'ensemble rpmd {beads}', 'dump_thermo 1',
                        'dump_xyz 1 trajectory.xyz force precision double', 'run 6'], bead_batch)


def source_ring(exe, root, model, structure, beads):
    root.mkdir()
    shutil.copyfile(model, root / 'nep.txt')
    (root / 'model.xyz').write_text(structure)
    execute(exe, root, ['potential nep.txt', 'kspace pppm 0.5', 'velocity 300 seed 113',
            'time_step 0.1', f'ensemble pimd {beads} 300 300 100', 'dump_pimd_restart 1', 'run 1'], 0)
    return root / 'restart_beads.xyz'


def large_water():
    lines = water().splitlines()
    atoms = []
    for i in range(4):
        for j in range(4):
            for k in range(2):
                for line in lines[2:]:
                    row = line.split()
                    pos = [float(x) + 13.5 * offset for x, offset in zip(row[1:4], (i, j, k))]
                    atoms.append(' '.join([row[0], *(str(x) for x in pos), *row[4:]]))
    assert len(atoms) == 2592
    header = lines[1].replace('13.5 0 0 0 13.5 0 0 0 13.5', '54 0 0 0 54 0 0 0 27')
    return '\n'.join([str(len(atoms)), header, *atoms]) + '\n'


def main():
    if len(sys.argv) != 3 or not all(Path(p).is_absolute() for p in sys.argv[1:]):
        raise SystemExit(__doc__)
    baseline, new = (Path(p).resolve(strict=True) for p in sys.argv[1:])
    with tempfile.TemporaryDirectory(prefix='gpumd_slots_npt_') as tmp:
        root = Path(tmp)
        model = root / 'model.txt'
        compact_model(model, n_max=8)
        for label, width, mixed in (('A', 4, False), ('B', 9, False), ('C', 2, True)):
            old, current = root / (label + '_old'), root / (label + '_new')
            npt(baseline, old, model, width, mixed)
            npt(new, current, model, width, mixed)
            for i in range(width):
                compare_case(f'{label} case {i}', old / f'case_{i:02}', current / f'case_{i:02}')
        checkpoint = source_ring(baseline, root / 'source', model, water(), 8)
        for width in (0, 2):
            old, current = root / f'D_old_{width}', root / f'D_new_{width}'
            ring(baseline, old, model, checkpoint, width, water(), 8)
            ring(new, current, model, checkpoint, width, water(), 8)
            compare_case(f'D bead batch {width}', old, current)
        compare_case('D new serial vs chunked', root / 'D_new_0', root / 'D_new_2')
        large_model = root / 'large_model.txt'
        text = model.read_text()
        assert text.count('cutoff 4 4 39 39') == 1
        large_model.write_text(text.replace('cutoff 4 4 39 39', 'cutoff 4 4 800 39'))
        structure = large_water()
        checkpoint = source_ring(baseline, root / 'large_source', large_model, structure, 16)
        old, current = root / 'E_old', root / 'E_new'
        ring(baseline, old, large_model, checkpoint, 0, structure, 16)
        log = ring(new, current, large_model, checkpoint, 0, structure, 16)
        assert 'PIMD neighbor slots: memory budget reached' in log, log
        compare_case('E shared fallback', old, current)
    print('PASS')


if __name__ == '__main__':
    main()
