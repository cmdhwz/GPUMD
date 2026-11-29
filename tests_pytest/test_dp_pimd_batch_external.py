"""Opt-in comparison using a four-bead RPMD restart and a canonical DP model.

Set GPUMD_DP_PIMD_FIXTURE to a directory containing model.xyz, dp_settings.txt,
frozen_model.pt2 and restart_beads.xyz. The restart must match the structure,
contain four beads and have temperature 300 K. The box must satisfy the DP
batch large-box restriction. Run with the suite's DeePMD-enabled gpumd binary.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest
from ase.io import read


def test_dp_pimd_batch_matches_serial(tmp_path, gpumd_command):
    fixture = os.environ.get('GPUMD_DP_PIMD_FIXTURE')
    if not fixture:
        pytest.skip('set GPUMD_DP_PIMD_FIXTURE to run the external DP batch test')
    fixture = Path(fixture)
    outputs = []
    for mode in ('off', 'on'):
        work = tmp_path / mode
        work.mkdir()
        for name in ('model.xyz', 'dp_settings.txt', 'frozen_model.pt2', 'restart_beads.xyz'):
            shutil.copy(fixture / name, work / name)
        (work / 'run.in').write_text('\n'.join([
            'potential dp_settings.txt frozen_model.pt2',
            f'pimd_bead_batch {mode}',
            'pimd_dp_batch_profile on',
            'ensemble rpmd 4 300',
            'read_pimd_restart restart_beads.xyz',
            'time_step 0.1',
            'dump_thermo 1',
            'dump_beads 1 1 1',
            'run 4',
            '',
        ]))
        result = subprocess.run([gpumd_command], cwd=work, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        if mode == 'on':
            assert 'DP ring-polymer bead batching is unavailable' not in result.stdout
            match = re.search(r'profiled interval \((\d+) force calls\)', result.stdout)
            assert match and int(match.group(1)) == 4, result.stdout
        outputs.append(work)

    serial, batch = outputs
    np.testing.assert_allclose(np.loadtxt(batch / 'thermo.out'), np.loadtxt(serial / 'thermo.out'),
                               rtol=1e-5, atol=1e-6)
    for bead in range(4):
        serial_frames = read(serial / f'beads_dump_{bead}.xyz', index=':')
        batch_frames = read(batch / f'beads_dump_{bead}.xyz', index=':')
        assert len(serial_frames) == len(batch_frames) == 4
        for reference, actual in zip(serial_frames, batch_frames):
            assert actual.get_chemical_symbols() == reference.get_chemical_symbols()
            np.testing.assert_allclose(actual.cell, reference.cell, rtol=0, atol=1e-8)
            np.testing.assert_allclose(actual.positions, reference.positions, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(actual.arrays['vel'], reference.arrays['vel'],
                                       rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(actual.get_forces(), reference.get_forces(),
                                       rtol=1e-5, atol=1e-6)

    # Thermostatted PIMD shares the bead force dispatch but has its own integrator.
    # Its RNG need not match the RPMD comparison, so this is a batch-call smoke test.
    work = tmp_path / 'pimd'
    work.mkdir()
    for name in ('model.xyz', 'dp_settings.txt', 'frozen_model.pt2', 'restart_beads.xyz'):
        shutil.copy(fixture / name, work / name)
    (work / 'run.in').write_text('\n'.join([
        'potential dp_settings.txt frozen_model.pt2',
        'pimd_bead_batch on',
        'pimd_dp_batch_profile on',
        'ensemble pimd 4 300 300 100',
        'read_pimd_restart restart_beads.xyz',
        'time_step 0.1',
        'run 2',
        '',
    ]))
    result = subprocess.run([gpumd_command], cwd=work, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'DP ring-polymer bead batching is unavailable' not in result.stdout
    match = re.search(r'profiled interval \((\d+) force calls\)', result.stdout)
    assert match and int(match.group(1)) == 2, result.stdout
