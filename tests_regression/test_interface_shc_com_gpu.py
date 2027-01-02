"""Run with python test_interface_shc_com_gpu.py /path/to/gpumd [--wpe]."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from test_nemd_spectra_gpu import MODEL, frame


def run(exe, root, backend, compact, guard, slip=False):
    root.mkdir()
    shutil.copyfile(MODEL, root / 'nep.txt')
    for lane in range(2):
        case = root / f'case_{lane}'
        case.mkdir()
        lines = frame(lane).splitlines()
        lines[1] += ':vel:R:3'
        for i in range(2, len(lines)):
            # Opposite translations, including a periodic seam crossing.
            row = lines[i].split()
            row[2] = str(float(row[2]) - 3.02)
            speed = -0.25 if lane else 0.25
            if slip and lane and i == len(lines) - 1:
                speed = 0.25
            lines[i] = ' '.join(row) + f' 0 {speed} 0'
        (case / 'model.xyz').write_text('\n'.join(lines) + '\n')
        (case / 'geometry.in').write_text(
            'axis x\nbin_width_A 5\ninterfaces 1 6\nmaterial_group 0\nbath_groups 0 0 1\n')
    (root / 'run.in').write_text(
        f'nvt_batch 2 . {backend}\npotential nep.txt\nvelocity 300 seed 41\n'
        'time_step 0.1\nensemble heat_lan 300 10000 10 0 1\n' +
        ('nemd_output compact 1\n' if compact else '') +
        'interface_geometry geometry.in geo\n'
        f'compute_interface_shc 1 2 4 33 1000 {guard} plane\ndump_restart 4\nrun 4\n')
    p = subprocess.run([exe], cwd=root, text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=120)
    if slip or guard == '0.04':
        assert p.returncode and 'exceeded max_reference_displacement_A' in p.stdout, p.stdout
        if slip:
            assert 'case_1/plane, displacement frame COM' in p.stdout, p.stdout
    else:
        assert p.returncode == 0, p.stdout
        files = ['restart.xyz', 'plane_shc.bin' if compact else 'plane_shc_blocks.out']
        return [(root / f'case_{lane}' / name).read_bytes() for lane in range(2) for name in files]


if __name__ == '__main__':
    exe = Path(sys.argv[1]).resolve(strict=True)
    backend = '' if '--wpe' in sys.argv else 'native'
    with tempfile.TemporaryDirectory() as tmp:
        for compact in (False, True):
            root = Path(tmp) / str(compact)
            root.mkdir()
            run(exe, root / 'lab', backend, compact, '0.04')
            expected = run(exe, root / 'control', backend, compact, '0.5')
            actual = run(exe, root / 'com', backend, compact, '0.04 com')
            assert actual == expected
            run(exe, root / 'slip', backend, compact, '0.04 com', True)
    print('PASS: independent COM guards, local displacement rejection and unchanged dynamics')
