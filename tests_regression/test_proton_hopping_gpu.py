#!/usr/bin/env python3
"""GPU regression: python test_proton_hopping_gpu.py /path/to/gpumd."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import importlib.util

REPLAY = Path(__file__).resolve().parent.parent / 'scripts/replay_proton_hopping.py'
spec = importlib.util.spec_from_file_location('replay', REPLAY)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

MODEL = Path(__file__).resolve().parent.parent / "tests_pytest/fixtures/models/nep_water.txt"
FRAME = '''3
Lattice="20 0 0 0 20 0 0 0 20" pbc="T T T" Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3
O 4 5 5 100000000 0 0 0
O 6 5 5 100000000 0 0 0
H 4.8 5 5 100000000 1 0 0
'''
FRAME_MIC = '''3
Lattice="20 0 0 0 20 0 0 0 20" pbc="T T T" Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3
O 0.2 5 5 100000000 0 0 0
O 18.2 5 5 100000000 0 0 0
H 19.4 5 5 100000000 -1 0 0
'''


def run(executable, directory, dwell, mode='', periodic=False):
    directory.mkdir()
    case = directory / "cases" / "case1"
    case.mkdir(parents=True)
    (case / "model.xyz").write_text(FRAME_MIC if periodic else FRAME)
    shutil.copyfile(MODEL, directory / "nep.txt")
    (directory / "run.in").write_text(
        "nvt_batch 1 cases native\npotential nep.txt\ntime_step 0.01\n"
        "ensemble nvt_lan 300 300 1000000000000\n"
        f"compute_proton_hopping 1 1.30 0.10 {dwell}{mode}\nrun 180\n")
    result = subprocess.run([str(executable)], cwd=directory, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    assert result.returncode == 0, result.stdout
    events = [line.split() for line in (case / "proton_events.out").read_text().splitlines()
              if not line.startswith("#")]
    rows = [line.split() for line in (case / "proton_hopping.out").read_text().splitlines()
            if not line.startswith("#")]
    assert rows and int(rows[-1][1]) == len(events), rows
    if mode:
        assert replay.verify(case / 'proton_segments.out') == 1
    if mode.endswith('geometry'):
        rows = [[float(v) for v in line.split()] for line in
                (case / 'proton_geometry.out').read_text().splitlines()
                if line and not line.startswith('#')]
        assert len(rows) == 2 and all(len(row) == 19 for row in rows), rows
        for phase, row in enumerate(rows):
            assert row[5] == phase and abs(row[6] - (-2 if periodic else 2)) < 1e-5
            assert abs(row[7]) < 1e-5 and abs(row[8]) < 1e-5
            h_x = (19.4 - row[phase] * 0.01) if periodic else (4.8 + row[phase] * 0.01)
            mic = lambda x: (x + 10) % 20 - 10
            assert abs(row[9] - abs(mic(h_x - (0.2 if periodic else 4)))) < 1e-4
            assert abs(row[10] - abs(mic(h_x - (18.2 if periodic else 6)))) < 1e-4
            assert row[11:] == [0, -1, 0, -1, 0, -1, 0, -1]
    return events, (case / 'proton_hopping.out').read_text()


def synthetic(root):
    header = '# new segment: schema=1 segment_id=0 dt_fs=0.2 interval_steps=10 maxOH_A=1.15 gap_A=0.1 dwell_fs=100 dwell_steps=500\n'
    end = '# end segment: last_sample_step=1500 rows={}\n'
    parts = [(3, 0, 0, 0), (3, 1, 10, 610), (3, 2, 620, 700),
             (3, 1, 710, 900), (3, 2, 910, 1500), (4, 0, 0, 1500)]
    (root / 'proton_segments.out').write_text(header + ''.join('%d %d %d %d\n' % p for p in parts) + end.format(len(parts)))
    (root / 'proton_initial.out').write_text(header + '3 1 10 510\n4 0 -1 -1\n' + end.format(2))
    (root / 'proton_events.out').write_text('# new segment: onset_ps confirm_ps H_ID from_O to_O\n0.182 0.282 3 1 2\n')
    (root / 'proton_hopping.out').write_text('# new segment: time_ps total_hops distinct_H hops_per_H_ps\n0.1 0 0 0\n0.3 1 1 1.666666667\n')
    path = root / 'proton_segments.out'
    assert replay.verify(path) == 1
    segment = replay.sections(path, True)[0]
    assert len(replay.replay(segment, 100)[2]) == 1
    assert len(replay.replay(segment, 10)[2]) == 3
    assert len(replay.replay(segment, 0)[2]) == 3
    original = path.read_text()
    for broken in [original.replace('620 700', '630 700'), original.split('# end segment:')[0]]:
        path.write_text(broken)
        try:
            replay.verify(path)
        except ValueError:
            pass
        else:
            raise AssertionError('broken segment accepted')
    path.write_text(original)
    long = root / 'long'
    long.mkdir()
    dt = 0.123456789
    last, onset = 1000000000, 999999991
    metadata = f'# new segment: schema=1 segment_id=0 dt_fs={dt} interval_steps=1 maxOH_A=1.15 gap_A=0.1 dwell_fs=0 dwell_steps=0\n'
    (long / 'proton_segments.out').write_text(metadata + f'3 1 0 {onset-1}\n3 2 {onset} {last}\n' + f'# end segment: last_sample_step={last} rows=2\n')
    (long / 'proton_initial.out').write_text(metadata + f'3 1 0 0\n# end segment: last_sample_step={last} rows=1\n')
    event_time = f'{onset * dt / 1000:.10g}'
    (long / 'proton_events.out').write_text(f'# new segment: events\n{event_time} {event_time} 3 1 2\n')
    t = last * dt / 1000
    (long / 'proton_hopping.out').write_text(f'# new segment: summary\n{t:.10g} 1 1 {1/t:.10g}\n')
    assert replay.verify(long / 'proton_segments.out') == 1
    (long / 'proton_geometry.out').write_text(metadata)
    try:
        replay.verify(long / 'proton_segments.out')
    except ValueError:
        pass
    else:
        raise AssertionError('interrupted geometry accepted')
    for value in ['-1', 'nan', 'inf']:
        result = subprocess.run([sys.executable, '-B', str(REPLAY), str(path), '--dwell-fs', value], capture_output=True)
        assert result.returncode != 0, value


def standalone(exe, root, batch, hac):
    root.mkdir()
    shutil.copyfile(MODEL, root / 'nep.txt')
    if batch:
        inputs = root / 'inputs'
        inputs.mkdir()
        for name in ('sample', 'second'):
            (inputs / (name + '.xyz')).write_text(FRAME)
        prefix = 'nve_batch 1 inputs 300 native\n'
        suffixes = ['_file_sample.out', '_file_second.out']
    else:
        (root / 'model.xyz').write_text(FRAME)
        prefix = ''
        suffixes = ['.out']
    (root / 'run.in').write_text(prefix + 'potential nep.txt\ntime_step 0.01\nensemble nve\n' +
                                 ('compute_hac 1 3 1\n' if hac else '') +
                                 'compute_proton_hopping 10 1.3 0.1 0.1 detail\nrun 13\n')
    result = subprocess.run([str(exe)], cwd=root, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=120)
    assert result.returncode == 0, result.stdout
    for suffix in suffixes:
        path = root / ('proton_segments' + suffix)
        assert replay.verify(path) == 1
        assert replay.sections(path, True)[0]['end']['last_sample_step'] == '10'


def mixed(exe, root):
    root.mkdir()
    case = root / 'cases' / 'case1'
    case.mkdir(parents=True)
    (case / 'model.xyz').write_text(FRAME)
    shutil.copyfile(MODEL, root / 'nep.txt')
    run = 'ensemble nvt_lan 300 300 1000000000000\n'
    (root / 'run.in').write_text('nvt_batch 1 cases native\npotential nep.txt\ntime_step 0.01\n' +
        run + 'compute_proton_hopping 10 1.3 0.1 0.1 detail\nrun 3\n' +
        run + 'compute_proton_hopping 10 1.3 0.1 0.1\nrun 3\n' +
        run + 'compute_proton_hopping 10 1.3 0.1 0.1 detail geometry\nrun 13\n')
    result = subprocess.run([str(exe)], cwd=root, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=120)
    assert result.returncode == 0, result.stdout
    assert replay.verify(case / 'proton_segments.out') == 2


def validation_cases(exe, root):
    root.mkdir()
    ensemble = 'ensemble nvt_lan 300 300 1000000000000\n'
    hopping = 'compute_proton_hopping 1 1.3 0.1 0'
    cases = [
        ('geometry_alone', hopping + ' geometry\nrun 1\n', False, 'compute_proton_hopping'),
        ('duplicate_detail', hopping + ' detail detail\nrun 1\n', False, 'compute_proton_hopping'),
        ('unknown_tail', hopping + ' detail unknown\nrun 1\n', False, 'compute_proton_hopping'),
        ('duplicate_command', hopping + '\n' + hopping + '\nrun 1\n', False, 'compute_proton_hopping'),
        ('later_detail_conflict', 'dump_xyz 1 proton_geometry.out\nrun 1\n' + ensemble +
         hopping + ' detail geometry\nrun 1\n', False, 'Conflicting'),
        ('old_mode_geometry_name', 'dump_xyz 1 proton_geometry.out\n' + hopping + '\nrun 1\n', True, ''),
    ]
    for name, commands, success, diagnostic in cases:
        work = root / name
        case = work / 'cases' / 'case1'
        case.mkdir(parents=True)
        (case / 'model.xyz').write_text(FRAME)
        shutil.copyfile(MODEL, work / 'nep.txt')
        (work / 'run.in').write_text('nvt_batch 1 cases native\npotential nep.txt\ntime_step 0.01\n' + ensemble + commands)
        result = subprocess.run([str(exe)], cwd=work, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=120)
        assert (result.returncode == 0) == success and diagnostic in result.stdout, (name, result.stdout)
        if success:
            assert (case / 'proton_geometry.out').exists()
    work = root / 'single_conflict'
    work.mkdir()
    (work / 'model.xyz').write_text(FRAME)
    shutil.copyfile(MODEL, work / 'nep.txt')
    (work / 'run.in').write_text('potential nep.txt\ntime_step 0.01\nensemble nve\n'
        'dump_xyz 1 proton_geometry.out\n' + hopping + ' detail geometry\nrun 1\n')
    result = subprocess.run([str(exe)], cwd=work, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=120)
    assert result.returncode != 0 and 'conflicts with proton hopping' in result.stdout, result.stdout


def simultaneous_final(exe, root):
    root.mkdir()
    case = root / 'cases' / 'case1'
    case.mkdir(parents=True)
    lines = FRAME.splitlines()
    atoms = lines[2:]
    shifted = [line.replace(' 5 5 ', ' 12 5 ', 1) for line in atoms]
    (case / 'model.xyz').write_text('6\n' + lines[1] + '\n' + '\n'.join(atoms + shifted) + '\n')
    shutil.copyfile(MODEL, root / 'nep.txt')
    (root / 'run.in').write_text('nvt_batch 1 cases native\npotential nep.txt\ntime_step 0.01\n'
        'ensemble nvt_lan 300 300 1000000000000\n'
        'compute_proton_hopping 10 1.3 0.1 0 detail geometry\nrun 30\n')
    result = subprocess.run([str(exe)], cwd=root, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=120)
    assert result.returncode == 0, result.stdout
    assert replay.verify(case / 'proton_segments.out') == 1
    events = replay.sections(case / 'proton_events.out')[0]['rows']
    assert {tuple(row[2:]) for row in events} == {('3', '1', '2'), ('6', '4', '5')}, events
    assert all(float(row[0]) == 0.0003 and row[0] == row[1] for row in events), events
    geometry = replay.sections(case / 'proton_geometry.out', True)[0]['rows']
    assert len(geometry) == 4
    for h in ('3', '6'):
        pair = sorted((row for row in geometry if row[2] == h), key=lambda row: row[5])
        assert len(pair) == 2 and [row[5] for row in pair] == ['0', '1']
        assert pair[0][:5] == pair[1][:5] and pair[0][6:] == pair[1][6:], pair
    segments = replay.sections(case / 'proton_segments.out', True)[0]
    assert segments['end']['last_sample_step'] == '30'
    assert {(row[0], row[1], row[2], row[3]) for row in segments['rows'] if row[2] == '30'} == {
        ('3', '2', '30', '30'), ('6', '5', '30', '30')}


def main():
    exe = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 and sys.argv[1] != '--synthetic' else None
    with tempfile.TemporaryDirectory(prefix="proton_hopping_") as tmp:
        root = Path(tmp)
        synthetic(root)
        if exe is None:
            print('proton hopping synthetic regression passed')
            return
        events, summary = run(exe, root / "crossing", 0.1)
        assert len(events) == 1 and events[0][2:] == ["3", "1", "2"], events
        assert float(events[0][1]) > float(events[0][0]), events
        assert not run(exe, root / "transient", 5)[0], "short residence must not confirm"
        for mode in [' detail', ' detail geometry']:
            assert run(exe, root / ('crossing' + mode.replace(' ', '_')), 0.1, mode) == (events, summary)
        assert len(run(exe, root / 'periodic', 0.1, ' detail geometry', True)[0]) == 1
        for batch in (False, True):
            for hac in (False, True):
                standalone(exe, root / f'standalone_{batch}_{hac}', batch, hac)
        mixed(exe, root / 'mixed')
        validation_cases(exe, root / 'validation')
        simultaneous_final(exe, root / 'simultaneous')
    print("proton hopping GPU regression passed")


if __name__ == "__main__":
    main()
