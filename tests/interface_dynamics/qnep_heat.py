#!/usr/bin/env python3
"""Run: python -B qnep_heat.py /abs/native/gpumd /abs/wpe/gpumd-wpe."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tests_regression'))
from test_qnep_hnemd_gpu import MODEL, water


def prepare(path):
    path.mkdir(parents=True)
    lines = water().splitlines()
    lines[1] += ':group:I:2'
    for i in range(2, len(lines)):
        z = float(lines[i].split()[3])
        lines[i] += f' {1 if z < 4.5 else 2 if z >= 9 else 0} 0'
    (path / 'model.xyz').write_text('\n'.join(lines) + '\n')
    (path / 'geometry.in').write_text(
        'axis z\nbin_width_A 4.5\ninterfaces 0\nmaterial_group 1\nbath_groups 0 1 2\n')


def execute(exe, path, commands):
    (path / 'run.in').write_text(commands)
    env = dict(os.environ, GPUMD_WPE_BATCH_CHECK_INTERVAL='0')
    result = subprocess.run([str(exe)], cwd=path, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    (path / 'run.log').write_text(result.stdout, encoding='utf-8')
    assert result.returncode == 0, f'{path}: exit {result.returncode}\n{result.stdout}'
    return result.stdout


def compare(a, b, rtol, atol):
    for name in ('local_flux_series.bin', 'interface_stress.out'):
        if name.endswith('.bin'):
            x, y = (np.fromfile(p / name, dtype=np.float64) for p in (a, b))
        else:
            x, y = (np.loadtxt(p / name, ndmin=2) for p in (a, b))
        assert x.size and x.shape == y.shape, (a, b, name, x.shape, y.shape)
        assert np.isfinite(x).all() and np.isfinite(y).all(), (a, b, name)
        np.testing.assert_allclose(x, y, rtol=rtol, atol=atol, err_msg=f'{a} vs {b}: {name}')
        print(name, 'max abs difference', np.max(np.abs(x - y)))


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    native, wpe = (Path(s).resolve(strict=True) for s in sys.argv[1:])
    root = Path(tempfile.mkdtemp(prefix='gpumd_qnep_heat_'))
    print('Results and logs:', root, flush=True)
    fields = ('interface_geometry geometry.in geo\n'
              'compute_local_flux_series 1 3 0 13.5\n'
              'compute_interface_profile 1 4 yes profile.out stress 1\n')
    for dump in (False, True):
        path = root / ('full' if dump else 'normal')
        prepare(path)
        shutil.copyfile(MODEL, path / 'nep.txt')
        execute(native, path, 'potential nep.txt\nkspace pppm 0.5\nvelocity 300 seed 41\n'
                'time_step 0.1\nensemble nve\n' + fields +
                ('dump_xyz 1 ref.xyz virial precision double\n' if dump else '') + 'run 4\n')
    compare(root / 'normal', root / 'full', 1e-6, 1e-8)

    energies = []
    for virial in (False, True):
        path = root / ('potential_virial' if virial else 'potential')
        prepare(path)
        shutil.copyfile(MODEL, path / 'nep.txt')
        execute(native, path, 'potential nep.txt\nkspace pppm 0.5\ntime_step 0.1\n'
                'ensemble nve\ndump_xyz 1 ref.xyz potential' +
                (' virial' if virial else '') + ' precision double\nrun 2\n')
        lines = (path / 'ref.xyz').read_text().splitlines()
        assert int(lines[0]) == 81 and len(lines) >= 83
        energies.append(np.array([float(line.split()[4]) for line in lines[2:83]]))
    np.testing.assert_allclose(energies[0], energies[1], rtol=0, atol=1e-5)
    print('potential max abs difference', np.max(np.abs(energies[0] - energies[1])))

    for width in (1, 2):
        path = root / f'wpe_{width}'
        path.mkdir()
        shutil.copyfile(MODEL, path / 'nep.txt')
        for i in range(2):
            prepare(path / f'case_{i}')
        log = execute(wpe, path, f'nvt_batch {width} . wpe\npotential nep.txt\n'
                      'kspace pppm 0.5\nvelocity 300 seed 41\ntime_step 0.1\n'
                      'ensemble nvt_lan 300 300 100\nrun 2\n'
                      'ensemble heat_lan 300 100 10 1 2\ncompute 0 1 1 temperature\n'
                      + fields + 'run 4\n')
        assert 'Experimental WPE nvt_batch:' in log, log
        assert 'using native GPUMD batch force evaluation' not in log, log
        assert 'fallback' not in log.lower(), log
    for i in range(2):
        a, b = (root / f'wpe_{width}' / f'case_{i}' for width in (1, 2))
        compare(a, b, 5e-3, 1e-6)
        x, y = (np.loadtxt(p / 'compute.out', ndmin=2)[:, -2:] for p in (a, b))
        assert x.shape == y.shape and x.shape[0] == 4 and np.isfinite(x).all() and np.isfinite(y).all()
        np.testing.assert_allclose(x, y, rtol=5e-3, atol=1e-6, err_msg=f'case_{i} bath energy')
        print(f'case_{i} bath energy max abs difference', np.max(np.abs(x-y)))
    print('PASS')


if __name__ == '__main__':
    main()
