#!/usr/bin/env python3
"""Run: python test_restrain_oh_gpu.py GPUMD [--before GPUMD] [--ice DIR]."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from test_proton_geometry_gpu import MODEL

WATER_MODEL = Path(__file__).resolve().parent.parent / 'tests_pytest/fixtures/models/nep_water.txt'


NVE_FRAME = '''3
Lattice="20 0 0 0 20 0 0 0 20" pbc="T T T" Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3
O 10 10 10 16 0 0 0
H 11.08 10 10 1 0 0.05 0
H 8.92 10 10 1 0 -0.05 0
'''
TRANSFER_FRAME = '''3
Lattice="20 0 0 0 20 0 0 0 20" pbc="T T T" Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3
O 9 10 10 16 -0.0025 0 0
H 10 10 10 1 0.04 0 0
O 11.4 10 10 16 0 0 0
'''


def launch(exe, root, model, commands, frame=None):
    root.mkdir()
    (root / 'nep.txt').write_text(model)
    (root / 'model.xyz').write_text(NVE_FRAME if frame is None else frame)
    (root / 'run.in').write_text(commands)
    result = subprocess.run([str(exe)], cwd=root, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, timeout=600)
    assert result.returncode == 0, result.stdout


def data(path):
    return np.array([[float(x) for x in line.split()] for line in path.read_text().splitlines()
                     if line and not line.startswith('#')])


def frames(path):
    with path.open() as stream:
        while True:
            count = stream.readline()
            if not count:
                return
            n = int(count)
            header = stream.readline()
            cell = np.array([float(x) for x in re.search(r'Lattice="([^"]+)"', header).group(1).split()]).reshape(3, 3)
            match = re.search(r'Properties=([^\s]+)', header)
            fields = match.group(1).split(':')
            names = [(fields[i], int(fields[i + 2])) for i in range(0, len(fields), 3)]
            rows = [stream.readline().split() for _ in range(n)]
            columns, offset = {}, 0
            for name, width in names:
                if name != 'species':
                    columns[name] = np.array([[float(x) for x in row[offset:offset + width]] for row in rows])
                offset += width
            yield cell, columns


def mic(delta, cell):
    frac = delta @ np.linalg.inv(cell)
    return (frac - np.rint(frac)) @ cell


def energy(pos, cell, power):
    distances = np.linalg.norm(mic(pos[1:] - pos[0], cell), axis=1)
    return np.sum(5 / power * np.maximum(distances - 1, 0) ** power)


def force_virial(exe, root):
    positions = np.array([[19.6, 5, 5], [0.7, 5.2, 5.1], [19.5, 6.1, 5.2], [19.6, 5, 5.98]])
    for tilt in (False, True):
        cell = np.array([[20., 0, 0], [2.0 if tilt else 0, 20, 0], [1.0 if tilt else 0, 1.5 if tilt else 0, 20]])
        header = '4\nLattice="' + ' '.join(map(str, cell.ravel())) + '" pbc="T T T" Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3\n'
        frame = header + ''.join(f'{s} {x[0]} {x[1]} {x[2]} 100000000 0 0 0\n' for s, x in zip(('O', 'H', 'H', 'H'), positions))
        for power in (2, 4):
            work = root / f'force_{tilt}_{power}'
            launch(exe, work, MODEL, 'potential nep.txt\nkspace pppm 0.5\ntime_step 0.000001\n'
                   f'restrain_oh O H 1 5 {power} 0 1.25\nensemble nve\n'
                   'dump_xyz 1 out.xyz force potential virial precision double\nrun 1\n', frame)
            actual_cell, fields = next(frames(work / 'out.xyz'))
            pos = fields['pos']
            h = 1e-5
            force = np.empty_like(pos)
            for i in range(len(pos)):
                for j in range(3):
                    delta = np.zeros_like(pos)
                    delta[i, j] = h
                    force[i, j] = -(energy(pos + delta, actual_cell, power) - energy(pos - delta, actual_cell, power)) / (2 * h)
            virial = np.empty((3, 3))
            for i in range(3):
                for j in range(3):
                    strain = np.zeros((3, 3))
                    strain[i, j] = h
                    plus, minus = np.eye(3) + strain, np.eye(3) - strain
                    virial[i, j] = -(energy(pos @ plus.T, actual_cell @ plus.T, power) -
                                     energy(pos @ minus.T, actual_cell @ minus.T, power)) / (2 * h)
            force_error = np.max(np.abs(fields['forces'] - force))
            virial_error = np.max(np.abs(fields['virial'].sum(axis=0).reshape(3, 3) - virial))
            print(f'force/virial p={power} triclinic={tilt}: {force_error:.3g}, {virial_error:.3g} eV/A, eV')
            assert force_error < 1e-6 and virial_error < 1e-6
            assert abs(fields['energy_atom'].sum() - energy(pos, actual_cell, power)) < 1e-6
            delta = mic(pos[1:] - pos[0], actual_cell)
            r = np.linalg.norm(delta, axis=1)
            excess = np.maximum(r - 1, 0)
            pair_energy = 5 / power * excess ** power
            pair_force = -5 * excess[:, None] ** (power - 1) * delta / r[:, None]
            pair_virial = np.einsum('ni,nj->nij', delta, pair_force) / 2
            atom_energy = np.r_[pair_energy.sum() / 2, pair_energy / 2]
            atom_virial = np.concatenate((pair_virial.sum(axis=0)[None], pair_virial))
            assert np.max(np.abs(fields['energy_atom'][:, 0] - atom_energy)) < 1e-6
            assert np.max(np.abs(fields['virial'].reshape(-1, 3, 3) - atom_virial)) < 1e-6
            assert np.max(np.abs(fields['forces'][3])) < 1e-12
            assert abs(fields['energy_atom'][3, 0]) < 1e-12 and np.max(np.abs(fields['virial'][3])) < 1e-12


def nve(exe, root):
    work = root / 'nve'
    launch(exe, work, MODEL, 'potential nep.txt\nkspace pppm 0.5\ntime_step 0.2\n'
           'restrain_oh O H 1 5 2 1\nensemble nve\ndump_thermo 1\n'
           'dump_xyz 1 track.xyz mass velocity potential precision double\nrun 2000\n')
    thermo = data(work / 'thermo.out')
    total = thermo[:, 1] + thermo[:, 2]
    slope = np.polyfit(np.arange(len(total)) * 0.0002, total, 1)[0]
    energy_range = np.ptp(total)
    momentum = np.array([(f['mass'] * f['vel']).sum(axis=0) for _, f in frames(work / 'track.xyz')])
    momentum_error = np.max(np.abs(momentum))
    logs = data(work / 'oh_wall.out')
    print(f'NVE energy range={energy_range:.8g} eV, slope={slope:.8g} eV/ps, absolute momentum={momentum_error:.8g} amu A/fs, hit frames={np.count_nonzero(logs[:, 1])}')
    assert len(total) == 2000 and np.count_nonzero(logs[:, 1]) > 0
    assert energy_range < 1e-3 and abs(slope) < 1e-3 and momentum_error < 1e-8


def hnemd(exe, before, root):
    common = ('potential nep.txt\ntime_step 0.05\n'
              'ensemble nvt_nhc 300 300 100\ncompute_hnemd 5 0.0001 0 0\ndump_thermo 5\nrun 100\n')
    model = WATER_MODEL.read_text()
    baseline = root / 'hnemd_base'
    launch(before or exe, baseline, model, common)
    for tag, wall in [('outside', 'restrain_oh O H 5 5 2 0\n'), ('zero', 'restrain_oh O H 1 0 2 0\n')]:
        work = root / ('hnemd_' + tag)
        launch(exe, work, model, wall + common)
        for name in ('thermo.out', 'kappa.out'):
            a, b = data(baseline / name), data(work / name)
            assert a.shape == b.shape and np.array_equal(a, b), (tag, name, np.max(np.abs(a-b)))
    print('HNEMD inactive wall: thermo and kappa exactly equal')


def transfer(exe, root):
    common = ('potential nep.txt\nkspace pppm 0.5\ntime_step 0.2\nensemble nve\n'
              'compute_proton_hopping 1 1.15 0.10 2 detail\nrun 150\n')
    for tag, wall, expected in [('free', '', 1), ('wall', 'restrain_oh O H 1.15 50 2 1\n', 0)]:
        work = root / ('transfer_' + tag)
        launch(exe, work, MODEL, wall + common, TRANSFER_FRAME)
        events = data(work / 'proton_events.out')
        print(f'transfer {tag}: {len(events)} hopping events')
        assert len(events) == expected
        if wall:
            assert np.any(data(work / 'oh_wall.out')[:, 1] > 0)


def persistence(exe, root):
    work = root / 'persistence'
    launch(exe, work, MODEL, 'potential nep.txt\nkspace pppm 0.5\ntime_step 0.2\n'
           'restrain_oh O H 5 50 2 0\nensemble nve\nrun 1\n'
           'restrain_oh off\nensemble nve\nrun 45\n'
           'restrain_oh O H 1.15 50 2 1\nensemble nve\nrun 1\n', TRANSFER_FRAME)
    log = data(work / 'oh_wall.out')
    assert len(log) == 1 and log[0, 3] > 1.3 and log[0, 4] > 0, log
    print(f'persistent binding: rOH={log[0, 3]:.8g} A, wall energy={log[0, 4]:.8g} eV')


def ice(exe, root, source):
    work = root / 'ice'
    model = (source / 'nep.txt').read_text()
    frame = (source / 'model.xyz').read_text()
    launch(exe, work, model, 'potential nep.txt\nkspace pppm 0.5\ntime_step 0.2\n'
           'restrain_oh O H 1.15 50 2 500\nensemble nvt_nhc 300 300 100\n'
           'compute_hnemd 100 0.0001 0 0\ncompute_proton_hopping 5 1.15 0.10 100 detail\n'
           'dump_thermo 100\nrun 2000\n', frame)
    wall = data(work / 'oh_wall.out')
    events = data(work / 'proton_events.out')
    print(f'ice diagnostic max rOH={wall[:, 3].max():.8g} A, hopping events={len(events)}')
    assert len(wall) == 4 and len(events) == 0
    assert np.max(wall[:, 3]) < 1.23, 'max rOH >= 1.23 A at a diagnostic step'


def barrier(exe, root):
    # One O-H leg lies in the switching region. Check the switch derivative too.
    frame = TRANSFER_FRAME.replace('11.4 10 10', '11.49 10.1 10')
    work = root / 'barrier'
    launch(exe, work, MODEL, 'potential nep.txt\nkspace pppm 0.5\ntime_step 0.000001\n'
           'restrain_oh O H barrier 0.1 0.3 1\nensemble nve\n'
           'dump_xyz 1 out.xyz force potential virial precision double\nrun 1\n', frame)
    cell, fields = next(frames(work / 'out.xyz'))
    pos = fields['pos']

    def potential(p):
        r = np.linalg.norm(mic(p[[0, 2]] - p[1], cell), axis=1)
        x = np.clip((1.7 - r) / .3, 0, 1)
        return .1 * np.exp(-.5 * ((r[0] - r[1]) / .3)**2) * np.prod(x**3 * (10 - 15*x + 6*x*x))

    f = np.zeros_like(pos)
    for i, j in np.ndindex(pos.shape):
        step = np.zeros_like(pos)
        step[i, j] = 1e-6
        f[i, j] = (potential(pos-step) - potential(pos+step)) / 2e-6
    np.testing.assert_allclose(fields['forces'], f, atol=1e-7)
    np.testing.assert_allclose(fields['energy_atom'][:, 0], [0, potential(pos), 0], atol=1e-8)
    v = np.einsum('ni,nj->nij', pos-pos[1], f)
    np.testing.assert_allclose(fields['virial'].reshape(-1, 3, 3), v, atol=1e-7)
    fixed = root / 'barrier_fixed'
    launch(exe, fixed, MODEL, 'potential nep.txt\nkspace pppm 0.5\ntime_step 0.000001\n'
           'restrain_oh O H barrier_fixed 0.1 0.3 1\nensemble nve\n'
           'dump_xyz 1 out.xyz force potential virial precision double\nrun 1\n', frame)
    _, fixed_fields = next(frames(fixed / 'out.xyz'))
    for key in ('forces', 'energy_atom', 'virial'):
        np.testing.assert_allclose(fixed_fields[key], fields[key], rtol=1e-7, atol=1e-8)


def fixed_pair_persistence(exe, root):
    frame = '''4
Lattice="20 0 0 0 20 0 0 0 20" pbc="T T T" Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3
O 9 10 10 100000000 0 0 0
H 10 10 10 100000000 0 0 0
O 11.8 10 10 100000000 0 0 0
O 13 10 10 100000000 -1 0 0
'''
    work = root / 'fixed_pair_persistence'
    launch(exe, work, MODEL, 'potential nep.txt\nkspace pppm 0.5\ntime_step 0.2\n'
           'restrain_oh O H barrier_fixed 0.1 0.3 1\nensemble nvt_lan 300 300 100000\n'
           'run 1\nensemble nve\ndump_xyz 1 out.xyz force potential precision double\nrun 10\n', frame)
    saw_new_neighbor = False
    for cell, fields in frames(work / 'out.xyz'):
        r = np.linalg.norm(mic(fields['pos'][[0, 2, 3]] - fields['pos'][1], cell), axis=1)
        x = np.clip((1.7 - r) / .3, 0, 1)
        switch = x**3 * (10 - 15*x + 6*x*x)
        def pair(i, j):
            return .1 * np.exp(-.5 * ((r[i] - r[j]) / .3)**2) * switch[i] * switch[j]
        fixed = pair(0, 1)
        dynamic = fixed + pair(0, 2) + pair(1, 2)
        np.testing.assert_allclose(fields['energy_atom'][:, 0].sum(), fixed, rtol=1e-6, atol=1e-8)
        if r[2] < r[1] and dynamic - fixed > 1e-3:
            saw_new_neighbor = True
    assert saw_new_neighbor, 'third oxygen did not become a nearer, active neighbor'


def selected_emd(exe, root, backend, barrier_mode='barrier'):
    setup = 'potential nep.txt\nkspace pppm 0.5\ntime_step 0.05\n'
    barrier = f'restrain_oh O H {barrier_mode} 0.05 0.08 2'
    sample = 'ensemble nve\ndump_thermo 3\ncompute_hac 2 10 1\nrun 120\n'
    stems = ['restart_step_0000005000', 'b', 'c']
    for stem in stems:
        case = root / 'cases' / stem
        case.mkdir(parents=True)
        (case / 'model.xyz').write_text(TRANSFER_FRAME)
    (root / 'inputs').mkdir()
    for stem in stems:
        (root / 'inputs' / (stem + '.xyz')).write_text(TRANSFER_FRAME)

    def run(tag, text, failure=False):
        work = root / tag
        work.mkdir()
        (work / 'nep.txt').write_text(MODEL)
        (work / 'model.xyz').write_text(TRANSFER_FRAME)
        (work / 'run.in').write_text(text)
        result = subprocess.run([exe], cwd=work, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=120)
        if failure:
            assert result.returncode and 'Unknown or repeated' in result.stdout, result.stdout
            assert not list(work.glob('hac_*.out'))
        else:
            assert result.returncode == 0, result.stdout
        return work

    single = run('emd_single', setup + barrier + '\n' + sample)
    batch = f'nve_batch 2 ../inputs 300 {backend}\n' + setup
    free = run('emd_free', batch + sample)
    all_on = run('emd_all', batch + barrier + '\n' + sample)
    mixed = run('emd_mixed', batch + barrier + ' only restart_step_0000005000 c\n' + sample)
    diagnostic = (mixed / 'batch_diagnostics.out').read_text()
    assert 'b.xyz (wall off)' in diagnostic and 'c.xyz -> oh_wall_file_c.out' in diagnostic
    run('emd_invalid', batch + barrier + ' only missing\n' + sample, True)
    run('emd_repeated', batch + barrier + ' only b b\n' + sample, True)
    for suffix in ('step_0000005000', 'file_b', 'file_c'):
        active = suffix != 'file_b'
        ref = all_on if active else free
        assert (mixed / f'oh_wall_{suffix}.out').exists() == active
        for prefix in ('thermo', 'hac'):
            file = f'{prefix}_{suffix}.out'
            np.testing.assert_allclose(data(mixed / file), data(ref / file), rtol=1e-6, atol=1e-11)
        hac = data(all_on / f'hac_{suffix}.out')
        np.testing.assert_allclose(hac[:, :6], data(single / 'hac.out')[:, :6], rtol=1e-6, atol=1e-11)
        assert np.max(abs(hac[:, 1:6])) > 1e-10
        assert np.max(abs(data(free / f'hac_{suffix}.out')[:, 1:6])) < 1e-12
    assert np.max(data(single / 'oh_wall.out')[:, 4]) > 0.04
    stages = 'nvt_batch 2 ../cases' + (' native' if backend == 'native' else '') + '\n'
    run('emd_stages', stages + setup + 'velocity 300 seed 17\nensemble nvt_lan 300 300 100\n'
        'run 2\n' + barrier + ' only b\n' + sample)
    for stem in stems:
        case = root / 'cases' / stem
        assert (case / 'oh_wall.out').exists() == (stem == 'b')
        assert data(case / 'hac.out').shape == (10, 11)
    print('EMD single, selected NVE batch and NVT-to-NVE passed:', backend)


def selected_hnemd(exe, root, backend, barrier_mode='barrier'):
    def run(label, select, width=3):
        work = root / label
        for name in 'abc':
            case = work / 'cases' / name
            case.mkdir(parents=True)
            (case / 'model.xyz').write_text(TRANSFER_FRAME)
        (work / 'nep.txt').write_text(MODEL)
        wall = '' if select is None else f'restrain_oh O H {barrier_mode} 0.1 0.3 1' + select + '\n'
        (work / 'run.in').write_text(
            f'hnemd_batch {width} cases single {backend}\npotential nep.txt\nkspace pppm 0.5\n'
            'time_step 0.05\nvelocity 300 seed 12345\nensemble nvt_lan 300 300 100\n'
            + wall + 'run 3\nensemble nvt_nhc 300 300 100\ncompute_hnemd 2 0 0 0.0001\nrun 10\n')
        p = subprocess.run([str(exe)], cwd=work, text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=120)
        if label == 'invalid':
            assert p.returncode and 'Unknown or repeated' in p.stdout, p.stdout
            return
        assert p.returncode == 0, p.stdout
        return work / 'cases'

    free = run('free_batch', None)
    all_on = run('all_batch', '')
    mixed = run('mixed_batch', ' only a c')
    one = run('one_batch', ' only b', 1)
    run('invalid', ' only missing')
    for name in 'abc':
        for path, active in [(mixed, name != 'b'), (one, name == 'b')]:
            for log in ('oh_wall.out', 'oh_wall_z.out'):
                assert (path / name / log).exists() == active
                if active:
                    assert data(path / name / log)[0, 4] > 0
            ref = all_on if active else free
            np.testing.assert_allclose(data(path / name / 'kappa_z.out'),
                                       data(ref / name / 'kappa_z.out'), rtol=1e-5, atol=1e-9)
    assert not np.array_equal(data(free / 'a/kappa_z.out'), data(all_on / 'a/kappa_z.out'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--before', type=Path)
    parser.add_argument('--ice', type=Path)
    parser.add_argument('--wpe', action='store_true')
    args = parser.parse_args()
    exe = args.executable.resolve(strict=True)
    before = args.before.resolve(strict=True) if args.before else None
    with tempfile.TemporaryDirectory(prefix='restrain_oh_') as tmp:
        root = Path(tmp)
        barrier(exe, root)
        fixed_pair_persistence(exe, root)
        selected_emd(exe, root, 'wpe' if args.wpe else 'native')
        selected_hnemd(exe, root, 'wpe' if args.wpe else 'native')
        fixed_emd = root / 'fixed_emd'
        fixed_emd.mkdir()
        selected_emd(exe, fixed_emd, 'wpe' if args.wpe else 'native', 'barrier_fixed')
        selected_hnemd(exe, root / 'fixed_hnemd', 'wpe' if args.wpe else 'native', 'barrier_fixed')
        force_virial(exe, root)
        nve(exe, root)
        hnemd(exe, before, root)
        transfer(exe, root)
        persistence(exe, root)
        if args.ice:
            ice(exe, root, args.ice.resolve(strict=True))
        else:
            print('SKIP: real ice HNEMD (--ice not supplied)')
    print('restrain_oh GPU regression passed')


if __name__ == '__main__':
    main()
