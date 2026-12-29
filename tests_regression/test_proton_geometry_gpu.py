#!/usr/bin/env python3
"""Run: python test_proton_geometry_gpu.py /path/to/gpumd [--wpe]."""
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

FRAME = '''7
Lattice="20 0 0 0 20 0 0 0 20" pbc="T T T" Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3
O 19 5 5 100000000 0 0 0
O 1 5 5 100000000 0 0 0
H 19.8 5 5 100000000 1 0 0
Na 19 7 5 100000000 0 0.2 0
Cl 1 3 5 100000000 0 -0.2 0
Na 1 7.1 5 100000000 0 0 0
Cl 19 2.9 5 100000000 0 0 0
'''
MODEL = ('nep4_charge2 4 H O Na Cl\ncutoff 4 4 39 39\nn_max 6 6\n'
         'basis_size 8 8\nl_max 4 2 0\nANN 30 0\n' +
         '0\n' * (5402 + 2016) + '1\n' * 42)
COMMAND = 'compute_proton_hopping 1 1.3 0.1 0.1 detail geometry\n'


def launch(exe, directory, text):
    (directory / 'nep.txt').write_text(MODEL)
    (directory / 'run.in').write_text(text)
    result = subprocess.run([str(exe)], cwd=directory, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    assert result.returncode == 0, result.stdout


def read_xyz(path):
    lines = path.read_text().splitlines()
    frames = []
    while lines:
        n = int(lines[0])
        lattice = list(map(float, re.search(r'Lattice="([^"]+)"', lines[1]).group(1).split()))
        positions = [list(map(float, row.split()[1:4])) for row in lines[2:2+n]]
        frames.append(([lattice[0], lattice[4], lattice[8]], positions))
        lines = lines[2+n:]
    return frames


def delta(a, b, cell):
    return [((b[i] - a[i] + cell[i] / 2) % cell[i]) - cell[i] / 2 for i in range(3)]


def distance(a, b, cell):
    return math.sqrt(sum(x*x for x in delta(a, b, cell)))


def verify(path, frames):
    rows = [[float(x) for x in line.split()] for line in path.read_text().splitlines()
            if line and not line.startswith('#')]
    assert len(rows) == 2 and all(len(row) == 19 for row in rows), rows
    assert rows[0][:5] == rows[1][:5] and rows[0][0] < rows[0][1], rows
    assert [int(x) for x in rows[0][2:5]] == [3, 1, 2], rows
    for phase, row in enumerate(rows):
        assert int(row[5]) == phase
        step = int(row[phase])
        cell, pos = frames[step - 1]
        vector = delta(pos[0], pos[1], cell)
        expected = vector + [distance(pos[2], pos[0], cell), distance(pos[2], pos[1], cell)]
        expected += [4, distance(pos[0], pos[3], cell), 7, distance(pos[0], pos[6], cell),
                     6, distance(pos[1], pos[5], cell), 5, distance(pos[1], pos[4], cell)]
        assert all(abs(a-b) < 1e-5 for a, b in zip(row[6:], expected)), (row, expected)
    assert abs(rows[0][9] - rows[1][9]) > 0.01, rows


def analytic():
    lines = FRAME.splitlines()[2:]
    atoms = [[float(x) for x in line.split()[1:4]] for line in lines]
    velocity = [[float(x) for x in line.split()[5:8]] for line in lines]
    return [([20., 20., 20.], [[x + step * 0.01 * v for x, v in zip(p, vel)]
                                for p, vel in zip(atoms, velocity)]) for step in range(1, 46)]


def main():
    exe = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix='salt_geometry_') as tmp:
        root = Path(tmp)
        single = root / 'single'
        single.mkdir()
        (single / 'model.xyz').write_text(FRAME)
        launch(exe, single, 'potential nep.txt\nkspace pppm 0.5\ntime_step 0.01\nensemble nve\n' +
               COMMAND + 'dump_xyz 1 trajectory.xyz precision double\nrun 45\n')
        verify(single / 'proton_geometry.out', read_xyz(single / 'trajectory.xyz'))
        for backend in ['native'] + (['wpe'] if '--wpe' in sys.argv else []):
            work = root / backend
            work.mkdir()
            restarts = work / 'restarts'
            restarts.mkdir()
            for i in range(2):
                (restarts / f'{i}.xyz').write_text(FRAME)
            launch(exe, work, f'nve_batch 2 restarts 300 {backend}\npotential nep.txt\n'
                   'kspace pppm 0.5\ntime_step 0.01\nensemble nve\n' + COMMAND + 'run 45\n')
            for i in range(2):
                verify(work / f'proton_geometry_file_{i}.out', analytic())
        work = root / 'npt'
        work.mkdir()
        for i in range(2):
            case = work / f'case_{i}'
            case.mkdir()
            frame = FRAME.replace('100000000', '1')
            if i:
                frame = frame.replace('7\n', '8\n', 1).replace('0 20 0 0 0 20', '0 21 0 0 0 20')
                frame += 'Na 10 10 10 1 0 0 0\n'
            (case / 'model.xyz').write_text(frame)
        launch(exe, work, 'npt_batch 2 .\npotential nep.txt\nkspace pppm 0.5\ntime_step 0.01\n'
               'ensemble npt_ber 300 300 1000000000000 1 100 1000\n' + COMMAND +
               'dump_xyz 1 trajectory.xyz precision double\nrun 45\n')
        for i in range(2):
            case = work / f'case_{i}'
            frames = read_xyz(case / 'trajectory.xyz')
            assert frames[0][0] != frames[-1][0], 'NPT cell did not change'
            verify(case / 'proton_geometry.out', frames)
    print('salt proton geometry GPU regression passed')


if __name__ == '__main__':
    main()
