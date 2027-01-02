"""Compare native Ewald and WPE PPPM qNEP SHC with the optional tiled backend."""
import argparse
import math
import os
from pathlib import Path
import subprocess

from test_qnep_shc import prepare, rows

STEPS, NC, BLOCK, OMEGA, PLANES = 281, 67, 139, 129, 3
OPTIONS = ('GPUMD_SHC_TILE_ATOMS', 'GPUMD_SHC_GPUS')


def positive(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('device_count must be a positive integer') from exc
    if number <= 0:
        raise argparse.ArgumentTypeError('device_count must be a positive integer')
    return number


def make_case(path, mode, solver):
    prepare(path, mode, solver, False)
    run = path / 'run.in'
    lines = []
    for line in run.read_text().splitlines():
        if line.startswith(('compute_interface_profile ', 'compute_interface_dos ', 'dump_interface_atoms ')):
            continue
        if line.startswith('compute_interface_shc '):
            fields = line.split()
            fields[2:5] = [str(NC), str(BLOCK), str(OMEGA)]
            line = ' '.join(fields)
        if line.startswith('run '):
            line = f'run {STEPS}'
        lines.append(line)
    run.write_text('\n'.join(lines) + '\n')


def execute(exe, path, options, success=True):
    env = os.environ.copy()
    for key in (*OPTIONS, 'SHC_REPLAY_FILE'):
        env.pop(key, None)
    env.update(options)
    result = subprocess.run([str(exe)], cwd=path, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (path / 'run.log').write_text(result.stdout)
    if success:
        assert result.returncode == 0, (path, result.returncode, result.stdout[-4000:])
    else:
        assert result.returncode != 0, (path, 'invalid setting was accepted')
        assert ('SHC tile environment options must be positive integers' in result.stdout or
                'Invalid tiled interface SHC GPU count' in result.stdout), (path, result.stdout[-4000:])
    return result.stdout


def compare(reference, tiled):
    specs = {
        'flux_plane_flux.out': (STEPS * PLANES, 7, {0, 2}, {5, 6}),
        'flux_shc_correlation.out': (2 * PLANES * (2 * NC - 1), 6, {0, 1, 2, 5}, set()),
        'flux_shc_blocks.out': (2 * PLANES * OMEGA, 11, {0, 3, 4}, set()),
        'flux_shc.out': (2 * PLANES * OMEGA, 18, {0, 3, 6, 7, 8}, {11, 13, 15, 17}),
    }
    for name, (count, width, integer_columns, nan_columns) in specs.items():
        a, b = rows(reference / name), rows(tiled / name)
        assert len(a) == len(b) == count, (name, len(a), len(b), count)
        assert all(len(row) == width for row in a + b), name
        scales = [max((abs(row[c]) for row in a + b if math.isfinite(row[c])), default=0.0)
                  for c in range(width)]
        for index, (left, right) in enumerate(zip(a, b)):
            for col, (x, y) in enumerate(zip(left, right)):
                if col in nan_columns and (name == 'flux_plane_flux.out' or left[7] == 1):
                    assert math.isnan(x) and math.isnan(y), (name, index, col, x, y)
                    continue
                assert math.isfinite(x) and math.isfinite(y), (name, index, col, x, y)
                if col in integer_columns:
                    assert x == y and x.is_integer(), (name, index, col, x, y)
                else:
                    tolerance = 1e-10 + 2e-6 * scales[col]
                    assert abs(x - y) <= tolerance, (name, index, col, x, y, tolerance)
    flux = rows(tiled / 'flux_plane_flux.out')
    assert {int(row[0]) for row in flux} == set(range(1, STEPS + 1))
    correlations = rows(tiled / 'flux_shc_correlation.out')
    assert {(int(r[0]), int(r[1]), int(r[2])) for r in correlations} == {
        (block, plane, lag) for block in range(2) for plane in range(PLANES)
        for lag in range(-NC + 1, NC)}
    assert all(int(r[5]) == BLOCK - abs(int(r[2])) for r in correlations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gpumd', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--devices', default=1, type=positive)
    parser.add_argument('--wpe-replay', type=Path, help='WPE test binary built with make_shc_replay.py')
    args = parser.parse_args()
    native = args.gpumd.resolve(strict=True)
    wpe = args.wpe_replay.resolve(strict=True) if args.wpe_replay else None
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    options = {'GPUMD_SHC_TILE_ATOMS': '257', 'GPUMD_SHC_GPUS': str(args.devices)}
    for mode in (1, 2):
        backends = [('native_ewald', native, 'ewald')]
        if wpe:
            backends.append(('wpe_pppm', wpe, 'pppm 1.0'))
        for backend, exe, solver in backends:
            cases = [root / f'charge{mode}_{backend}_{kind}' for kind in ('default', 'tiled')]
            for path in cases:
                make_case(path, mode, solver)
            execute(exe, cases[0], {})
            tiled_options = dict(options)
            if backend == 'wpe_pppm':
                replay = cases[0] / 'replay.bin'
                assert replay.stat().st_size == 281 * 1080 * 4 * 3 * 8, replay
                tiled_options['SHC_REPLAY_FILE'] = str(replay)
            log = execute(exe, cases[1], tiled_options)
            if backend == 'wpe_pppm':
                assert not (cases[1] / 'replay.bin').exists(), cases[1]
            assert 'Interface SHC tiled history:' in log, (cases[1], 'tiled backend not activated')
            compare(*cases)
            print(f'PASS charge{mode} {backend}', flush=True)

    for index, (key, value) in enumerate((
            ('GPUMD_SHC_TILE_ATOMS', ''), ('GPUMD_SHC_TILE_ATOMS', '0'),
            ('GPUMD_SHC_TILE_ATOMS', '-1'), ('GPUMD_SHC_TILE_ATOMS', 'abc'),
            ('GPUMD_SHC_TILE_ATOMS', '1x'), ('GPUMD_SHC_GPUS', '0'),
            ('GPUMD_SHC_GPUS', '-1'), ('GPUMD_SHC_GPUS', 'abc'),
            ('GPUMD_SHC_GPUS', '2147483647'))):
        path = root / f'invalid_{index}'
        make_case(path, 1, 'ewald')
        execute(native, path, {key: value}, success=False)
    print('PASS invalid tile options and all qNEP tiled comparisons', flush=True)


if __name__ == '__main__':
    main()
