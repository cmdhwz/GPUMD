"""Run with a USE_NETCDF=1 executable, optionally followed by --wpe."""
import argparse
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

from test_qnep_pimd_batch_gpu import compact_model, continuation, execute, frame, run


def phase(path):
    lines = path.read_text().splitlines()
    n = int(lines[0])
    return [float(x) for i, line in enumerate(lines) if i % (n + 2) >= 2
            for x in line.split()[1:]]


def match(a, b, atol=1e-10):
    left, right = phase(a), phase(b)
    assert len(left) == len(right) > 0
    assert all(math.isclose(x, y, rel_tol=1e-8, abs_tol=atol) for x, y in zip(left, right)), (
        a, b, max(abs(x-y) for x, y in zip(left, right)))


def check(exe, root, wpe):
    model = root / 'nep.txt'
    compact_model(model)
    source = root / 'batch'
    lines = run(exe, source, model, 2, wpe=wpe, cdf=True)
    # The existing continuation test renames a backup to restart_beads.xyz.
    continuation(exe, source, root / 'continued', lines)
    (root / 'model.xyz').write_text(frame(1))
    base = ['potential nep.txt', 'kspace pppm 0.5', 'time_step 0.1']
    pimd = 'ensemble pimd 4 300 300 100'
    execute(exe, root, base + ['velocity 300 seed 42', pimd, 'dump_pimd_restart 2 backups cdf',
                               'run 2', pimd, 'dump_pimd_restart 2 backups', 'run 2'])
    cdf = root / 'restart_beads.cdf'
    xyz = root / 'restart_beads.xyz'
    assert cdf.read_bytes().startswith(b'\x89HDF')
    assert (root / 'backups/restart_beads_step_0000000002.cdf').read_bytes() == cdf.read_bytes()
    assert (root / 'backups/restart_beads_step_0000000004.xyz').read_bytes() == xyz.read_bytes()
    shutil.copyfile(cdf, root / 'input.xyz')
    restart = ['read_pimd_restart input.xyz']
    execute(exe, root, base + restart + [pimd, 'dump_pimd_restart 2 - cdf', 'run 4'])
    shutil.copyfile(cdf, root / 'full.cdf')
    execute(exe, root, base + restart + [pimd, 'dump_pimd_restart 2 - cdf', 'run 2'])
    shutil.copyfile(cdf, root / 'split.cdf')
    execute(exe, root, base + ['read_pimd_restart split.cdf', pimd, 'dump_pimd_restart 2', 'run 2'])
    shutil.copyfile(xyz, root / 'split.xyz')
    # Compare identical elapsed steps, including stochastic thermostat updates.
    execute(exe, root, base + restart + [pimd, 'dump_pimd_restart 4', 'run 4'])
    # Restart recomputes the force after the integrator's float PBC projection.
    match(xyz, root / 'split.xyz', atol=1e-6)
    shutil.copyfile(xyz, root / 'text.cdf')
    for mode in ('rpmd', 'trpmd'):
        for name in ('full', 'text'):
            execute(exe, root, base + [f'read_pimd_restart {name}.cdf', f'ensemble {mode} 4',
                                       'dump_pimd_restart 1', 'run 1'])
            shutil.copyfile(xyz, root / f'{mode}_{name}.xyz')
        match(root / f'{mode}_full.xyz', root / f'{mode}_text.xyz', atol=1e-6 if wpe else 1e-10)
    (root / 'run.in').write_text('\n'.join(base + restart + ['ensemble rpmd 2', 'run 1']) + '\n')
    result = subprocess.run([exe], cwd=root, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=60)
    assert result.returncode and 'dimensions' in result.stdout, result.stdout


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--wpe', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='pimd_cdf_') as tmp:
        check(args.executable.resolve(strict=True), Path(tmp), args.wpe)
    print('PIMD CDF restart checks passed')
