#!/usr/bin/env python3
"""GPU regression: python3 test_nemd_spectra_gpu.py /path/to/gpumd."""
from pathlib import Path
import math
import shutil
import subprocess
import sys
import tempfile

from test_nvt_batch_gpu import MODEL, compare_xyz


def rows(path):
    result = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        result.append([item if item in ('x', 'y', 'z') else float(item)
                       for item in line.split()])
    return result


def frame(index):
    length = 36 + 2 * index
    positions = [(2, 3, 3), (3, 3, 3), (10, 3, 3), (5, 3, 3),
                 (6.5, 3, 3), (7.9, 3, 3), (5.7, 4.4, 3)]
    if index:
        positions.append((7, 4.5, 3))
    lines = [str(len(positions)), f'Lattice="{length} 0 0 0 {length} 0 0 0 {length}" '
             'pbc="T T T" Properties=species:S:1:pos:R:3:group:I:1']
    for i, (x, y, z) in enumerate(positions):
        lines.append(f'C {x} {y} {z} {i if i < 3 else 3}')
    return '\n'.join(lines) + '\n'


def run(executable, work, width, diagnostics=True, bad=None):
    work.mkdir()
    shutil.copyfile(MODEL, work / 'nep.txt')
    for i in range(2):
        case = work / f'case_{i}'
        case.mkdir()
        (case / 'model.xyz').write_text(frame(i))
        (case / 'geometry.in').write_text(
            f'axis x\nbin_width_A 5\ninterfaces 1 {6 + i * 0.5}\n'
            'material_group 0\nbath_groups 0 0 1\n')
    spectra = ('interface_geometry geometry.in geo\n'
               'compute_interface_dos 1 2 4 33 1000 0 2 -1 dos_all\n'
               'compute_interface_dos 2 2 4 33 1000 1 2 0 dos_type\n'
               'compute_interface_shc 2 2 4 33 1000 0.5 shc\n')
    (work / 'run.in').write_text(
        f'nvt_batch {width} . native\npotential nep.txt\nvelocity 300 seed 41\n'
        'time_step 1\nfix 2\nensemble nvt_lan 300 300 100\nrun 2\n'
        'fix 2\nensemble heat_lan 300 100 10 0 1\ncompute 0 1 1 temperature\n'
        + (bad if bad is not None else spectra if diagnostics else '')
        + 'dump_xyz 1 trajectory.xyz velocity precision double\nrun 10\n')
    proc = subprocess.run([str(executable)], cwd=work, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    if bad is not None:
        assert proc.returncode != 0, proc.stdout
        return
    assert proc.returncode == 0, proc.stdout
    return [work / f'case_{i}' for i in range(2)]


def compare_rows(left, right):
    a, b = rows(left), rows(right)
    assert a and len(a) == len(b), (left, right, len(a), len(b))
    for x, y in zip(a, b):
        assert len(x) == len(y), (left, x, y)
        for u, v in zip(x, y):
            if isinstance(u, str) or isinstance(v, str):
                assert u == v, (left, u, v)
                continue
            assert (math.isnan(u) and math.isnan(v)) or math.isclose(
                u, v, rel_tol=3e-4, abs_tol=3e-5), (left, u, v)


def check(case):
    compute = rows(case / 'compute.out')
    flux = rows(case / 'shc_plane_flux.out')
    assert len(compute) == 10 and len(flux) == 5, (compute, flux)
    for row in flux:
        step = int(row[0])
        assert step in (2, 4, 6, 8, 10), row
        assert all(math.isclose(a, b, rel_tol=2e-4, abs_tol=2e-6)
                   for a, b in zip(row[-2:], compute[step - 1][-2:])), row
    assert any(abs(row[3]) > 1e-12 for row in flux), flux
    for prefix in ('dos_all', 'dos_type'):
        vacf = rows(case / f'{prefix}_vacf.out')
        assert vacf and any(math.isfinite(row[-2]) and abs(row[-2]) > 1e-12 for row in vacf), vacf
        assert rows(case / f'{prefix}_vdos.out')
    assert rows(case / 'shc_shc_correlation.out')
    assert rows(case / 'shc_shc.out')
    assert rows(case / 'shc_shc_blocks.out')


def main():
    if len(sys.argv) != 2:
        raise SystemExit(f'Usage: {sys.argv[0]} /path/to/gpumd')
    executable = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='gpumd_nemd_spectra_') as tmp:
        root = Path(tmp)
        reference = run(executable, root / 'width1', 1)
        actual = run(executable, root / 'width2', 2)
        plain = run(executable, root / 'plain', 2, diagnostics=False)
        suffixes = ('dos_all_vacf.out', 'dos_all_vdos.out', 'dos_type_vacf.out',
                    'dos_type_vdos.out', 'shc_plane_flux.out', 'shc_shc_correlation.out',
                    'shc_shc.out', 'shc_shc_blocks.out')
        for a, b, c in zip(reference, actual, plain):
            check(a)
            check(b)
            compare_xyz(a / 'trajectory.xyz', b / 'trajectory.xyz', 10, expected_columns=(7,))
            compare_xyz(b / 'trajectory.xyz', c / 'trajectory.xyz', 10, expected_columns=(7,))
            for suffix in suffixes:
                compare_rows(a / suffix, b / suffix)
        run(executable, root / 'bad_prefix', 2, bad=(
            'interface_geometry geometry.in geo\n'
            'compute_interface_shc 2 2 4 33 1000 0.5 ../bad\n'))
        run(executable, root / 'collision', 2, bad=(
            'interface_geometry geometry.in geo\n'
            'compute_interface_dos 1 2 4 33 1000 0 2 -1 same\n'
            'compute_interface_dos 1 2 4 33 1000 0 2 -1 same\n'))
    print('PASS: nvt_batch NEMD spectra GPU regression')


if __name__ == '__main__':
    main()
