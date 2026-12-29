#!/usr/bin/env python3
"""Compare qNEP mixed small-box batches against independent trajectories."""
import argparse
from pathlib import Path
import tempfile

import test_qnep_md_batch_gpu as batch
from test_nvt_batch_gpu import compare_thermo, compare_xyz
from test_qnep_hnemd_gpu import compact_model


def frame(index):
    size = (11.5, 7.8, 11.5, 7.8)[index]
    lines = ["24", f'Lattice="{size} 0 0 0 {size} 0 0 0 {size}" '
             'pbc="T T T" Properties=species:S:1:pos:R:3:vel:R:3']
    for i in range(2):
        for j in range(2):
            for k in range(2):
                x, y, z = ((v + .5) * size / 2 for v in (i, j, k))
                for symbol, dx, dy in (("O", 0, 0), ("H", .9572, 0),
                                       ("H", -.239987, .927297)):
                    lines.append(f"{symbol} {x + dx:.6f} {y + dy:.6f} {z:.6f} 0 0 0")
    if index == 2:
        lines = lines[:-3]
        lines[0] = '21'
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    exe = parser.parse_args().executable.resolve(strict=True)
    batch.frame = frame
    with tempfile.TemporaryDirectory(prefix='qnep_verlet_') as tmp:
        root = Path(tmp)
        model = root / 'compact.txt'
        compact_model(model)
        original = model.read_text(encoding='utf-8')
        for mode in (1, 2):
            model.write_text(original.replace('nep4_charge1', f'nep4_charge{mode}', 1), encoding='utf-8')
            for npt in (False, True):
                one = root / f'{mode}_{npt}_one'
                grouped = root / f'{mode}_{npt}_grouped'
                batch.structures(exe, one, model, 1, npt)
                batch.structures(exe, grouped, model, 2, npt)
                for i in range(4):
                    a, b = one / f'case_{i}', grouped / f'case_{i}'
                    steps = 4 if npt else 2
                    compare_xyz(a / 'trajectory.xyz', b / 'trajectory.xyz', steps,
                                rel_tol=5e-4, abs_tol=1e-4)
                    compare_thermo(a / 'thermo.out', b / 'thermo.out', steps=steps,
                                   rel_tol=5e-4, abs_tol=1e-4)
    print('qNEP mixed small-box Verlet GPU regression passed')


if __name__ == '__main__':
    main()
