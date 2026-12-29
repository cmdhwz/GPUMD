#!/usr/bin/env python3
"""Compare a heterogeneous NVT-to-NVE batch with NVE runs from saved restarts."""
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

MODEL = Path(__file__).resolve().parent.parent / "tests_pytest/fixtures/models/nep_water.txt"
REPLAY = Path(__file__).resolve().parent.parent / 'scripts/replay_proton_hopping.py'


def frame(count, length):
    rows = []
    for i in range(count):
        x = 3 + i * 3
        rows += [f"O {x} 3 3 0.0001 0.0002 -0.0001",
                 f"H {x + 0.96} 3 3 -0.001 0.0003 0.0004"]
    return (f'{len(rows)}\nLattice="{length} 0 0 0 {length} 0 0 0 {length}" '
            'pbc="T T T" Properties=species:S:1:pos:R:3:vel:R:3\n' + '\n'.join(rows) + '\n')


def execute(exe, root):
    result = subprocess.run([str(exe)], cwd=root, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, timeout=180)
    assert result.returncode == 0, result.stdout


def data(path):
    return [[float(x) for x in line.split()] for line in path.read_text().splitlines()
            if line and not line.startswith('#')]


def compare(left, right):
    a, b = data(left), data(right)
    assert len(a) == len(b) and a, (left, right)
    for row_a, row_b in zip(a, b):
        assert len(row_a) == len(row_b)
        for x, y in zip(row_a, row_b):
            assert math.isclose(x, y, rel_tol=2e-4, abs_tol=1e-8), (left, right, x, y)


def header(path, key):
    for line in path.read_text().splitlines():
        if line.startswith('# ' + key + ' '):
            return float(line.split()[2])
    raise AssertionError((path, key))


def main():
    exe = Path(sys.argv[1]).resolve(strict=True)
    # No HAC is required for a final NVE stage with hopping and thermo.
    with tempfile.TemporaryDirectory(prefix='nvt_nve_hop_') as tmp:
        root = Path(tmp)
        shutil.copyfile(MODEL, root / 'nep.txt')
        for name in ['a', 'b']:
            (root / name).mkdir()
            (root / name / 'model.xyz').write_text(frame(2, 20))
        (root / 'run.in').write_text(
            'nvt_batch 2 .\npotential nep.txt\nvelocity 300 seed 20261222\n'
            'time_step 0.5\nensemble nvt_lan 300 300 100\nrun 2\n'
            'time_step 0.2\nensemble nvt_lan 300 300 100\nrun 2\n'
            'ensemble nvt_lan 300 300 200\nrun 2\n'
            'ensemble nve\ndump_thermo 50\ncompute_proton_hopping 50 1.15 0.10 100\nrun 100\n')
        execute(exe, root)
        for name in ['a', 'b']:
            case = root / name
            assert len(data(case / 'thermo.out')) == 2
            assert data(case / 'proton_hopping.out')[-1][0] == 0.02
            assert not (case / 'hac.out').exists()
    with tempfile.TemporaryDirectory(prefix='nvt_nve_hac_') as tmp:
        root = Path(tmp)
        shutil.copyfile(MODEL, root / 'nep.txt')
        for name, n, length in [('case_a', 2, 20), ('case_b', 3, 24)]:
            (root / name).mkdir()
            (root / name / 'model.xyz').write_text(frame(n, length))
        hop = 'compute_proton_hopping 1 1.30 0.10 0.1 detail\n'
        temperatures = 'batch_temperature case_a 300 300\nbatch_temperature case_b 400 400\n'
        (root / 'run.in').write_text(
            'nvt_batch 2 . native\npotential nep.txt\ntime_step 0.1\n'
            'ensemble nvt_lan 300 300 100\n' + temperatures + hop + 'run 4\n'
            'ensemble nvt_lan 300 300 100\n' + temperatures + hop + 'dump_restart 4\nrun 4\n'
            'ensemble nve\ncompute_hac 1 3 1\nhac_terms on\n' + hop + 'run 8\n')
        execute(exe, root)
        for name, temp, length in [('case_a', 300, 20), ('case_b', 400, 24)]:
            case = root / name
            terms = case / 'hac_terms.out'
            assert header(terms, 'temperature_K') == temp
            assert math.isclose(header(terms, 'volume_A3'), length ** 3)
            for filename in ['proton_hopping.out', 'proton_events.out']:
                assert (case / filename).read_text().count('# new segment:') == 3
            subprocess.run([sys.executable, '-B', str(REPLAY), str(case / 'proton_segments.out')], check=True)
            reference = root / ('reference_' + name)
            reference.mkdir()
            (reference / 'inputs').mkdir()
            shutil.copyfile(case / 'restart.xyz', reference / 'inputs' / 'sample.xyz')
            shutil.copyfile(MODEL, reference / 'nep.txt')
            (reference / 'run.in').write_text(
                f'nve_batch 1 inputs {temp} native\npotential nep.txt\ntime_step 0.1\n'
                'ensemble nve\ncompute_hac 1 3 1\nhac_terms on\nrun 8\n')
            execute(exe, reference)
            compare(case / 'hac.out', reference / 'hac_file_sample.out')
            compare(terms, reference / 'hac_terms_file_sample.out')
    print('Heterogeneous NVT-to-NVE HAC regression passed')


if __name__ == '__main__':
    main()
