"""Run with a NetCDF-enabled gpumd [--wpe] and h5py."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import h5py
import numpy as np

from test_qnep_hnemd_gpu import compact_model
from test_qnep_md_batch_gpu import execute


def check(exe, root, wpe):
    compact_model(root / 'nep.txt')
    cases = [root / f'case_{i}' for i in range(2)]
    for case in cases:
        case.mkdir()
        (case / 'model.xyz').write_text(
            '3\nLattice="13.5 0 0 0 13.5 0 0 0 13.5" pbc="T T T" Properties=species:S:1:pos:R:3:vel:R:3\n'
            'O 4 4 4 0 0 0\nH 5 4 4 0 0 0\nO 6.4 4 4 0 0 0\n')
        (case / 'pairs.dat').write_text(
            'proton_pairs_v1\ngeom OHO 2.2 2.65 0.8 120 0.02\ngeom OHCl 2.2 2.65 0.8 120 0.02\n1 0 2\n')
    base = ['potential nep.txt', 'kspace pppm 0.5', 'time_step 0.1']
    batch = ['pimd_batch 2 .' + (' wpe' if wpe else '')] + base + ['seed 113', 'pimd_beads case_1 4']
    execute(exe, root, batch + ['ensemble pimd 2 280 280 100', 'batch_temperature case_1 320 320',
                               'dump_pimd_restart 2 - cdf', 'run 2', 'ensemble pimd 2 280 280 100',
                               'batch_temperature case_1 320 320', 'dump_pimd_restart 2', 'run 2'])
    for case, fmt in zip(cases, ('xyz', 'cdf')):
        (case / f'restart_beads.{fmt}').rename(case / 'input.dat')
    restart = ['read_pimd_restart input.dat']
    for ensemble in ('pimd 2 300 300 100', 'rpmd 2', 'trpmd 2'):
        execute(exe, root, batch + restart + [f'ensemble {ensemble}', 'dump_restart 2',
                'dump_beads 2 1 0', 'dump_pimd_restart 3 backups cdf', 'run 5'])
        assert not (root / 'restart.xyz').exists()
        for case, beads in zip(cases, (2, 4)):
            # The last centroid is step 4, independent of the step 3 bead checkpoint.
            lines = (case / 'restart.xyz').read_text().splitlines()
            assert len(lines) == 5 and lines[0] == '3'
            assert [row.split()[0] for row in lines[2:]] == ['O', 'H', 'O']
            centroid = np.loadtxt(case / 'restart.xyz', skiprows=2, usecols=(1, 2, 3, 5, 6, 7))
            # Trajectory files append across runs, so select the last frame.
            frames = [np.loadtxt((case / f'beads_dump_{k}.xyz').read_text().splitlines()[-3:],
                                 usecols=range(1, 7)) for k in range(beads)]
            np.testing.assert_allclose(centroid, np.mean(frames, axis=0), rtol=0, atol=6e-9)
            latest = case / 'restart_beads.cdf'
            with h5py.File(latest) as h:
                assert h['position'].shape == (beads, 3, 3)
            assert any(f.read_bytes() == latest.read_bytes() for f in (case / 'backups').glob('*.cdf'))
    observe = ['compute_proton_ring 1 pairs pairs.dat', 'dump_pimd_restart 4', 'run 4']

    def target(case):
        header = (case / 'restart_beads.xyz').read_text().splitlines()[1]
        return float(re.search(r'temperature=(\S+)', header).group(1))

    for mode, suffix, expected in [('rpmd', '', [280, 320]), ('trpmd', ' 300', [300, 300])]:
        log = execute(exe, root, batch + restart + [f'ensemble {mode} 2{suffix}'] + observe)
        assert ('WPE qNEP shared PIMD queue' if wpe else 'native qNEP batch') in log
        assert [target(case) for case in cases] == expected
        for case in cases:
            output = case / 'proton_s0001.nc'
            with h5py.File(output) as h:
                assert h.attrs['ensemble'].decode() == mode and h.attrs['complete'].item() == 1
                assert h['block_range'][:].tolist() == [[1, 4]]
            output.rename(case / f'{mode}.nc')

    def reject(lines, message):
        (root / 'run.in').write_text('\n'.join(lines) + '\n')
        p = subprocess.run([exe], cwd=root, text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=60)
        assert p.returncode and message in p.stdout, p.stdout

    reject(batch + ['ensemble rpmd 2 300', 'run 1'], 'read_pimd_restart')
    reject(batch + restart + ['ensemble rpmd 2', 'dump_restart 1', 'dump_xyz 1 restart.xyz', 'run 1'],
           'trajectory overlaps')
    reject(batch + ['read_pimd_restart restart.xyz', 'ensemble rpmd 2', 'dump_restart 1', 'run 1'],
           'would overwrite')
    reject(batch + restart + ['ensemble trpmd 2 0', 'run 1'], 'positive and finite')
    old = cases[0] / 'input.dat'
    old.write_text(re.sub(r' temperature=\S+', '', old.read_text()))
    reject(batch + restart + ['ensemble rpmd 2', 'run 1'], 'Missing temperature')
    execute(exe, root, batch + restart + ['ensemble rpmd 2 305', 'dump_pimd_restart 1', 'run 1'])
    assert [target(case) for case in cases] == [305, 305]
    # Resume at the boundary into an implicit-temperature TRPMD stage.
    execute(exe, root, batch + ['read_pimd_restart restart_beads.xyz continue',
            'ensemble rpmd 2 305', 'dump_pimd_restart 1', 'run 1',
            'ensemble trpmd 2', 'dump_pimd_restart 2 - cdf', 'run 2'])
    for case in cases:
        with h5py.File(case / 'restart_beads.cdf') as h:
            assert h.attrs['temperature'].item() == 305
    execute(exe, cases[0], ['potential ../nep.txt'] + base[1:] + restart +
            ['ensemble rpmd 2 310', 'dump_pimd_restart 1', 'run 1'])
    assert target(cases[0]) == 310


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(sys.argv[1]).resolve(strict=True), Path(tmp), '--wpe' in sys.argv)
    print('PASS: direct XYZ/CDF ring dynamics, temperatures and proton statistics')
