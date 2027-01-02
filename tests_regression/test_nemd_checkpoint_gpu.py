#!/usr/bin/env python3
"""GPU regression: python3 test_nemd_checkpoint_gpu.py /path/to/gpumd."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from test_nemd_spectra_gpu import MODEL, frame, rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from nemd_checkpoint import read, restore


def check(case):
    slots = [case / 'nemd_slot0.bin', case / 'nemd_slot1.bin']
    states = [read(path) for path in slots]
    assert sorted(state['step'] for state in states) == [8, 12]
    compute = rows(case / 'compute.out')
    for state in states:
        np.testing.assert_allclose(state['energy'], compute[state['step'] - 1][-2:], rtol=1e-5, atol=1e-7)
    latest = slots[[state['step'] for state in states].index(12)]
    output = case / 'restored.xyz'
    restore(latest, case / 'model.xyz', output)
    expected = (case / 'restart.xyz').read_text().splitlines()
    actual = output.read_text().splitlines()
    assert expected[:2] == actual[:2] and len(expected) == len(actual)
    for reference, restored in zip(expected[2:], actual[2:]):
        a, b = reference.split(), restored.split()
        assert a[0] == b[0] and a[8:] == b[8:]
        np.testing.assert_array_equal(np.array(a[1:8], float), np.array(b[1:8], float))
    original = output.read_bytes()
    try:
        restore(latest, case / 'model.xyz', output)
    except FileExistsError:
        pass
    else:
        raise AssertionError('existing output overwritten')
    assert output.read_bytes() == original
    payload = latest.read_bytes()
    for index, damaged in enumerate((payload[:-1], payload[:150] + bytes([payload[150] ^ 1]) + payload[151:])):
        bad = case / f'bad{index}.bin'; bad.write_bytes(damaged)
        try:
            restore(bad, case / 'model.xyz', case / f'bad{index}.xyz')
        except ValueError:
            pass
        else:
            raise AssertionError('damaged checkpoint accepted')
        assert not (case / f'bad{index}.xyz').exists()
    changed = case / 'wrong_model.xyz'
    lines = (case / 'model.xyz').read_text().splitlines()
    row = lines[2].split(); row[-1] = '1' if row[-1] != '1' else '0'; lines[2] = ' '.join(row)
    changed.write_text('\n'.join(lines) + '\n')
    try:
        restore(latest, changed, case / 'wrong.xyz')
    except ValueError:
        pass
    else:
        raise AssertionError('wrong group accepted')


def main():
    if len(sys.argv) != 2:
        raise SystemExit(f'Usage: {sys.argv[0]} /path/to/gpumd')
    executable = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='gpumd_nemd_checkpoint_') as temp:
        root = Path(temp); shutil.copyfile(MODEL, root / 'nep.txt')
        for i in range(2):
            case = root / f'case_{i}'; case.mkdir()
            (case / 'model.xyz').write_text(frame(i))
            (case / 'geometry.in').write_text(
                f'axis x\nbin_width_A 5\ninterfaces 1 {6 + i * 0.5}\n'
                'material_group 0\nbath_groups 0 0 1\n')
        (root / 'run.in').write_text(
            'nvt_batch 2 . native\npotential nep.txt\nvelocity 300 seed 41\n'
            'time_step 1\nfix 2\nensemble nvt_lan 300 300 100\nrun 2\n'
            'fix 2\nensemble heat_lan 300 100 10 0 1\n'
            'nemd_output compact 2\nnemd_checkpoint 4\ncompute 0 1 1 temperature\n'
            'interface_geometry geometry.in geo\ncompute_interface_profile 1 4 no profile.bin\n'
            'dump_restart 12\nrun 12\n')
        proc = subprocess.run([str(executable)], cwd=root, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        assert proc.returncode == 0, proc.stdout
        for i in range(2):
            check(root / f'case_{i}')
    print('PASS: compact NEMD checkpoint GPU regression')


if __name__ == '__main__':
    main()
