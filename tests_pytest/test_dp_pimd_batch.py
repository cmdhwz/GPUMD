"""GPU regressions for independent pressure ramps with the DeePMD/PT2 adapter."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

import numpy as np
import pytest


def _structure(length, molecules):
    atoms = []
    for i in range(molecules):
        x, y, z = 0.7 + 2.25*i, 0.8 + 2.1*i, 0.8 + 2.0*i
        atoms.extend([f'O {x} {y} {z}', f'H {x+0.96} {y} {z}', f'H {x-0.24} {y+0.93} {z}'])
    return (f'{len(atoms)}\nLattice="{length} 0 0 0 {length+0.2} 0 0 0 {length+0.4}" '
            'pbc="T T T" Properties=species:S:1:pos:R:3\n' + '\n'.join(atoms) + '\n')


def _run(binary, directory, width, mode, second, checkpoints=None, dump_every=1,
         b_range='4 -2', expected_error=None):
    for case, model in [('A', _structure(5.1, 2)), ('B', second)]:
        path = directory / case
        path.mkdir(parents=True)
        (path / 'model.xyz').write_text(model)
        if checkpoints:
            shutil.copyfile(checkpoints[case], path / 'restart_beads.xyz')
    lines = [f'pimd_batch {width} .']
    lines += ['potential ../dp.txt ../model.pt2', f'dp_batch {mode}']
    lines += ['seed 314159', 'time_step 0.1']
    if checkpoints:
        lines.append('read_pimd_restart restart_beads.xyz continue')
    stages = [('pimd 4 300 300 100 0 2 100 100', b_range),
              ('pimd_scr 4 300 300 100 2 2 2 0 0 0 100 110 120 130 140 150 100',
               '-2 -2 -2 0 0 0 1 3 4 0.8 -1.2 0.6')]
    for ensemble, targets in stages:
        lines += [f'ensemble {ensemble}', f'npt_pressure B {targets}',
                  f'dump_thermo {dump_every}', f'dump_beads {dump_every} 1 1',
                  'dump_pimd_restart 2 backups', 'run 4']
    (directory / 'run.in').write_text('\n'.join(lines) + '\n')
    completed = subprocess.run([binary], cwd=directory, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, timeout=300)
    if expected_error:
        assert completed.returncode != 0 and expected_error in completed.stdout, completed.stdout
    else:
        assert completed.returncode == 0, completed.stdout


def _checkpoints(run, step_a, step_b):
    return {case: run / case / 'backups' / f'restart_beads_step_{step:010d}.xyz'
            for case, step in [('A', step_a), ('B', step_b)]}


def _bead_data(path):
    frames = []
    with path.open() as f:
        for count in f:
            next(f)  # Time and cell; the per-step cell is checked in thermo.out.
            frames.append([[float(v) for v in next(f).split()[1:]] for _ in range(int(count))])
    return np.asarray(frames)


def _compare_case(actual, reference, start=0, stride=1, cross_backend=False):
    a, b = (np.loadtxt(p / 'thermo.out', ndmin=2) for p in (actual, reference))
    assert a.shape == b[start::stride].shape == (len(range(start, 8, stride)), 18)
    np.testing.assert_allclose(a, b[start::stride], rtol=1e-4, atol=5e-5)
    for k in range(4):
        a, b = (_bead_data(p / f'beads_dump_{k}.xyz') for p in (actual, reference))
        b = b[start::stride]
        assert a.shape == b.shape
        # Position, velocity, then the three physical force components for every atom.
        np.testing.assert_allclose(a[:, :, :6], b[:, :, :6], rtol=1e-5, atol=2e-6)
        if cross_backend:
            error = np.abs(a[:, :, 6:] - b[:, :, 6:])
            frame_scale = np.max(np.abs(b[:, :, 6:]), axis=(1, 2))
            # FP32 reductions in the two graph paths differ at the scale of the
            # frame's forces, including components whose own value is near zero.
            assert np.all(np.max(error, axis=(1, 2)) <= 5e-5 + 1e-5 * frame_scale)
            assert np.all(np.sqrt(np.mean(error**2, axis=(1, 2))) <= 2e-5 + 3e-6 * frame_scale)
        else:
            np.testing.assert_allclose(a[:, :, 6:], b[:, :, 6:], rtol=1e-4, atol=5e-5)


def test_dp_pimd_replica_ramps(tmp_path, gpumd_command):
    model = os.getenv('GPUMD_DP_TEST_MODEL')
    if not model:
        pytest.skip('Set GPUMD_DP_TEST_MODEL to a water-compatible atomic-virial PT2 model.')
    with zipfile.ZipFile(model) as archive:
        meta = json.loads(archive.read(next(s for s in archive.namelist()
                                            if s.endswith('/extra/metadata.json'))))
    types = meta['type_map']
    assert {'O', 'H'} <= set(types) and meta['rcut'] > 5.1 and meta['do_atomic_virial']
    (tmp_path / 'dp.txt').write_text(f"dp {len(types)} {' '.join(types)}\n")
    shutil.copyfile(model, tmp_path / 'model.pt2')
    reference, packed, changed, resumed = (tmp_path / name for name in
                                           ('single', 'packed', 'changed', 'resumed'))
    second = _structure(5.8, 1)
    _run(gpumd_command, reference, 1, 'off', second)
    _run(gpumd_command, packed, 2, 'on', second)
    _run(gpumd_command, changed, 2, 'on', _structure(5.4, 2), dump_every=2)
    _run(gpumd_command, resumed, 2, 'on', second, checkpoints=_checkpoints(packed, 2, 6))
    for case, resume_step in [('A', 2), ('B', 6)]:
        _compare_case(packed / case, reference / case, cross_backend=True)
        _compare_case(resumed / case, packed / case, start=resume_step)
        thermo = np.loadtxt(packed / case / 'thermo.out')
        # Deterministic, isotropic first segment; verify against that lane's own pressure in GPa.
        step_pressures = thermo[:4, 3:6].mean(axis=1)
        start, stop = (0, 2) if case == 'A' else (4, -2)
        targets = start + (stop - start) * np.arange(4) / 4
        expected_scale = 1.0 + (step_pressures - targets) / (3 * 100 * 100)
        lengths = thermo[:4, [9, 13, 17]]
        initial = np.array([5.1, 5.3, 5.5] if case == 'A' else [5.8, 6.0, 6.2])
        previous_lengths = np.vstack([initial, lengths[:-1]])
        np.testing.assert_allclose(lengths / previous_lengths,
                                   np.broadcast_to(expected_scale[:, None], (4, 3)), rtol=2e-9)
        assert np.any(np.abs(thermo[4:, [10, 11, 12, 14, 15, 16]]) > 1e-9)
    _compare_case(changed / 'A', packed / 'A', start=1, stride=2)

    duplicate = tmp_path / 'duplicate'
    for case, step in [('A', 4), ('B', 6)]:
        folder = duplicate / case
        folder.mkdir(parents=True)
        shutil.copyfile(packed / 'A' / 'model.xyz', folder / 'model.xyz')
        checkpoint = packed / 'A' / 'backups' / f'restart_beads_step_{step:010d}.xyz'
        shutil.copyfile(checkpoint, folder / 'restart_beads.xyz')
    shutil.copyfile(resumed / 'run.in', duplicate / 'run.in')
    bad = subprocess.run([gpumd_command], cwd=duplicate, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, timeout=300)
    assert bad.returncode != 0 and 'Duplicate PIMD random stream' in bad.stdout, bad.stdout


def test_dp_fixed_cell_sparse_output(tmp_path, gpumd_command):
    model = os.getenv('GPUMD_DP_TEST_MODEL')
    if not model:
        pytest.skip('Set GPUMD_DP_TEST_MODEL to a water-compatible atomic-virial PT2 model.')
    with zipfile.ZipFile(model) as archive:
        meta = json.loads(archive.read(next(s for s in archive.namelist()
                                            if s.endswith('/extra/metadata.json'))))
    (tmp_path / 'dp.txt').write_text(f"dp {len(meta['type_map'])} {' '.join(meta['type_map'])}\n")
    shutil.copyfile(model, tmp_path / 'model.pt2')
    for name, interval in [('dense', 1), ('sparse', 4)]:
        directory = tmp_path / name
        for case, structure in [('A', _structure(5.1, 2)), ('B', _structure(5.8, 1))]:
            path = directory / case
            path.mkdir(parents=True)
            (path / 'model.xyz').write_text(structure)
        (directory / 'run.in').write_text('\n'.join([
            'pimd_batch 2 .', 'potential ../dp.txt ../model.pt2', 'dp_batch on',
            'seed 314159', 'time_step 0.1', 'ensemble pimd 4 300 300 100',
            f'dump_thermo {interval}', f'dump_beads {interval} 1 1', 'run 8', '']))
        completed = subprocess.run([gpumd_command], cwd=directory, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, timeout=300)
        assert completed.returncode == 0, completed.stdout
    for case in ('A', 'B'):
        dense = tmp_path / 'dense' / case
        sparse = tmp_path / 'sparse' / case
        np.testing.assert_allclose(np.loadtxt(sparse / 'thermo.out', ndmin=2),
                                   np.loadtxt(dense / 'thermo.out', ndmin=2)[3::4],
                                   rtol=1e-5, atol=5e-6)
        for bead in range(4):
            np.testing.assert_allclose(_bead_data(sparse / f'beads_dump_{bead}.xyz'),
                                       _bead_data(dense / f'beads_dump_{bead}.xyz')[3::4],
                                       rtol=1e-5, atol=5e-6)
