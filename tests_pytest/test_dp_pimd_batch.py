"""GPU regressions for independent pressure ramps with NEP and the DeePMD/PT2 adapter."""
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
         b_range='4 -2', expected_error=None, beads_b=None, nvt=False):
    for case, model in [('A', _structure(5.1, 2)), ('B', second)]:
        path = directory / case
        path.mkdir(parents=True)
        (path / 'model.xyz').write_text(model)
        if checkpoints:
            shutil.copyfile(checkpoints[case], path / 'restart_beads.xyz')
    lines = [f'pimd_batch {width} .']
    if mode == 'nep':
        lines.append('potential ../nep.txt')
    else:
        lines += ['potential ../dp.txt ../model.pt2', f'dp_batch {mode}']
    lines += ['seed 314159', 'time_step 0.1']
    if beads_b is not None:
        lines.append(f'pimd_beads B {beads_b}')
    if checkpoints:
        lines.append('read_pimd_restart restart_beads.xyz continue')
    stages = [('pimd 4 300 300 100 0 2 100 100', b_range),
              ('pimd_scr 4 300 300 100 2 2 2 0 0 0 100 110 120 130 140 150 100',
               '-2 -2 -2 0 0 0 1 3 4 0.8 -1.2 0.6')]
    if nvt:
        stages = [('pimd 4 300 300 100', None)] * 2
    for ensemble, targets in stages:
        lines.append(f'ensemble {ensemble}')
        if targets is not None:
            lines.append(f'npt_pressure B {targets}')
        lines += [f'dump_thermo {dump_every}', f'dump_beads {dump_every} 1 1',
                  'dump_pimd_restart 2 backups', 'run 4']
    (directory / 'run.in').write_text('\n'.join(lines) + '\n')
    completed = subprocess.run([binary], cwd=directory, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, timeout=300)
    if expected_error:
        assert completed.returncode != 0 and expected_error in completed.stdout, completed.stdout
    else:
        assert completed.returncode == 0, completed.stdout
    return completed.stdout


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


def _compare_case(actual, reference, start=0, stride=1, beads=4):
    a, b = (np.loadtxt(p / 'thermo.out', ndmin=2) for p in (actual, reference))
    assert a.shape == b[start::stride].shape == (len(range(start, 8, stride)), 18)
    np.testing.assert_allclose(a, b[start::stride], rtol=1e-4, atol=5e-5)
    for k in range(beads):
        a, b = (_bead_data(p / f'beads_dump_{k}.xyz') for p in (actual, reference))
        b = b[start::stride]
        assert a.shape == b.shape
        # Position, velocity, then the three physical force components for every atom.
        np.testing.assert_allclose(a[:, :, :6], b[:, :, :6], rtol=1e-5, atol=2e-6)
        np.testing.assert_allclose(a[:, :, 6:], b[:, :, 6:], rtol=1e-4, atol=5e-5)


def test_nep_pimd_mixed_beads(tmp_path, gpumd_command):
    shutil.copyfile(Path(__file__).parent / 'fixtures/models/nep_water.txt', tmp_path / 'nep.txt')
    second = _structure(5.8, 1)
    reference, packed, resumed = (tmp_path / name for name in ('single', 'packed', 'resumed'))
    _run(gpumd_command, reference, 1, 'nep', second, beads_b=6)
    output = _run(gpumd_command, packed, 2, 'nep', second, beads_b=6)
    _run(gpumd_command, resumed, 2, 'nep', second,
         checkpoints=_checkpoints(packed, 4, 6), beads_b=6)
    assert '2 lanes, 10 frames' in output and 'local ETA' in output
    assert 'Box matrix h' not in output
    for case, beads, start in [('A', 4, 4), ('B', 6, 6)]:
        assert len(list((packed / case).glob('beads_dump_*.xyz'))) == beads
        _compare_case(packed / case, reference / case, beads=beads)
        _compare_case(resumed / case, packed / case, start=start, beads=beads)


def test_nep_pimd_nvt_sparse_sampling(tmp_path, gpumd_command):
    shutil.copyfile(Path(__file__).parent / 'fixtures/models/nep_water.txt', tmp_path / 'nep.txt')
    dense, sparse = tmp_path / 'dense', tmp_path / 'sparse'
    second = _structure(5.8, 1)
    _run(gpumd_command, dense, 2, 'nep', second, nvt=True)
    _run(gpumd_command, sparse, 2, 'nep', second, dump_every=2, nvt=True)
    for case in ('A', 'B'):
        _compare_case(sparse / case, dense / case, start=1, stride=2)


def test_nep_pimd_neighbor_growth(tmp_path, gpumd_command):
    model = (Path(__file__).parent / 'fixtures/models/nep_water.txt').read_text()
    original = 'cutoff 6.0 4.0 251 80'
    assert original in model
    for name, text in [('reference', model), ('growth', model.replace(original, 'cutoff 6.0 4.0 3 2'))]:
        (tmp_path / name).mkdir()
        (tmp_path / name / 'nep.txt').write_text(text)
        output = _run(gpumd_command, tmp_path / name / 'run', 2, 'nep', _structure(5.8, 1), nvt=True)
        if name == 'growth':
            assert output.count('Small-box neighbor storage') >= 2, output
    for case in ('A', 'B'):
        _compare_case(tmp_path / 'growth' / 'run' / case, tmp_path / 'reference' / 'run' / case)


@pytest.mark.parametrize(('override', 'error'), [
    ('3', 'even bead count'),
    ('4\npimd_beads B 6', 'Duplicate pimd_beads'),
    ('4\npimd_beads missing 4', 'Unknown pimd_beads case'),
])
def test_pimd_beads_invalid(tmp_path, gpumd_command, override, error):
    shutil.copyfile(Path(__file__).parent / 'fixtures/models/nep_water.txt', tmp_path / 'nep.txt')
    _run(gpumd_command, tmp_path / 'invalid', 2, 'nep', _structure(5.8, 1),
         beads_b=override, expected_error=error)


def _check_single_bead_force(binary, bead_file, directory):
    # Replay one bead in its own final cell with the ordinary, one-system NEP evaluator.
    lines = bead_file.read_text().splitlines()
    atoms = int(lines[0])
    frame = lines[-(atoms + 2):]
    expected = [[float(v) for v in row.split()[-3:]] for row in frame[2:]]
    directory.mkdir()
    (directory / 'model.xyz').write_text('\n'.join(frame) + '\n')
    (directory / 'run.in').write_text('potential ../nep.txt\ntime_step 1e-9\nensemble nve\n'
                                      'dump_xyz 1 result.xyz force precision double\nrun 1\n')
    subprocess.run([binary], cwd=directory, check=True, timeout=300)
    forces = _bead_data(directory / 'result.xyz')[0, :, -3:]
    np.testing.assert_allclose(forces, expected, rtol=1e-4, atol=5e-5)


def test_nep_pimd_replica_ramps(tmp_path, gpumd_command):
    shutil.copyfile(Path(__file__).parent / 'fixtures/models/nep_water.txt', tmp_path / 'nep.txt')
    second = _structure(5.8, 1)
    reference, packed, changed, resumed, rejected = (tmp_path / name for name in
        ('single', 'packed', 'changed', 'resumed', 'rejected'))
    _run(gpumd_command, reference, 1, 'nep', second)
    _run(gpumd_command, packed, 2, 'nep', second)
    _run(gpumd_command, changed, 2, 'nep', second, b_range='0 2')
    # A is exactly at the segment boundary; B is already partway through its SCR ramp.
    snapshots = _checkpoints(packed, 4, 6)
    # Older V2 files carried the stream and pressure history but no case name.
    checkpoint = snapshots['A'].read_text()
    tag = next(t for t in checkpoint.splitlines()[1].split() if t.startswith('batch_state=3,'))
    old_tag = tag.replace('batch_state=3,', 'batch_state=2,', 1).rsplit(',', 1)[0]
    snapshots['A'] = tmp_path / 'legacy_v2.xyz'
    snapshots['A'].write_text(checkpoint.replace(tag, old_tag, 1))
    _run(gpumd_command, resumed, 2, 'nep', second, checkpoints=snapshots)
    for case, start in [('A', 4), ('B', 6)]:
        _compare_case(packed / case, reference / case)
        _compare_case(resumed / case, packed / case, start=start)
        _check_single_bead_force(gpumd_command, packed / case / 'beads_dump_2.xyz',
                                 tmp_path / f'bead_{case}')
    _compare_case(changed / 'A', packed / 'A')
    # Both B runs start with the same microscopic stress. Only the applied target changes.
    original, perturbed = (np.loadtxt(p / 'B/thermo.out')[0, [9, 13, 17]]
                           for p in (packed, changed))
    np.testing.assert_allclose((perturbed - original) / [5.8, 6.0, 6.2],
                               -(0 - 4) / (3 * 100 * 100), rtol=0, atol=2e-9)
    _run(gpumd_command, rejected, 1, 'nep', second, checkpoints=snapshots, b_range='10 -2',
         expected_error='matching run protocol')
    assert not (rejected / 'A/thermo.out').exists()

    # Both cases in 'changed' had identical first-stage targets. Swap complete inputs,
    # including model.xyz, so neither atom ordering nor the schedule exposes the swap.
    swapped = tmp_path / 'swapped'
    same_ramp = _checkpoints(changed, 2, 4)
    for dest, src in [('A', 'B'), ('B', 'A')]:
        (swapped / dest).mkdir(parents=True)
        shutil.copyfile(changed / src / 'model.xyz', swapped / dest / 'model.xyz')
        shutil.copyfile(same_ramp[src], swapped / dest / 'restart_beads.xyz')
    (swapped / 'run.in').write_text((resumed / 'run.in').read_text().replace(
        'npt_pressure B 4 -2', 'npt_pressure B 0 2'))
    bad = subprocess.run([gpumd_command], cwd=swapped, capture_output=True, text=True, timeout=300)
    assert bad.returncode != 0 and 'case B cannot continue case A' in bad.stdout + bad.stderr
    assert not (swapped / 'A/thermo.out').exists()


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
        _compare_case(packed / case, reference / case)
        _compare_case(resumed / case, packed / case, start=resume_step)
        thermo = np.loadtxt(packed / case / 'thermo.out')
        # Deterministic, isotropic first segment; verify against that lane's own pressure in GPa.
        previous_pressures = thermo[:3, 3:6].mean(axis=1)
        start, stop = (0, 2) if case == 'A' else (4, -2)
        targets = start + (stop - start) * np.arange(1, 4) / 4
        expected_scale = 1.0 + (previous_pressures - targets) / (3 * 100 * 100)
        lengths = thermo[:4, [9, 13, 17]]
        np.testing.assert_allclose(lengths[1:] / lengths[:-1],
                                   np.broadcast_to(expected_scale[:, None], (3, 3)), rtol=2e-9)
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
