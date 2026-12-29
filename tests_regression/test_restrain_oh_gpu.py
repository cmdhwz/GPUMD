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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--before', type=Path)
    parser.add_argument('--ice', type=Path)
    args = parser.parse_args()
    exe = args.executable.resolve(strict=True)
    before = args.before.resolve(strict=True) if args.before else None
    with tempfile.TemporaryDirectory(prefix='restrain_oh_') as tmp:
        root = Path(tmp)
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
