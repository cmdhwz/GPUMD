#!/usr/bin/env python3
"""GPU regression: python3 tests_regression/test_qnep_hnemd_gpu.py /path/to/gpumd-wpe [--wpe]."""

import argparse
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "tests_pytest/fixtures/models/qnep_mode1_water.txt"
STEPS = 20
INTERVAL = 2
FIELD = 0.0001


def water():
    # 13.5 A > 3 * 4 A cutoff; intact water molecules with fixed initial velocities.
    lines = ["81", 'Lattice="13.5 0 0 0 13.5 0 0 0 13.5" '
             'pbc="T T T" Properties=species:S:1:pos:R:3:vel:R:3']
    for i in range(3):
        for j in range(3):
            for k in range(3):
                x, y, z = 4.5 * i + 1, 4.5 * j + 1, 4.5 * k + 1
                for atom, (symbol, dx, dy) in enumerate((("O", 0, 0), ("H", .9572, 0), ("H", -.239987, .927297))):
                    v = (i * 9 + j * 3 + k) * 3 + atom
                    lines.append(f"{symbol} {x + dx:.6f} {y + dy:.6f} {z:.6f} "
                                 f"{0.001 * math.sin(v):.8f} {0.001 * math.cos(v):.8f} "
                                 f"{0.001 * math.sin(2 * v):.8f}")
    return "\n".join(lines) + "\n"


def compact_model(path, n_max=6):
    assert n_max in (6, 8)
    # Insert zero channels between active ones so the last channel stays nonzero.
    pad = (n_max - 4) // 2
    lines = [line.strip() for line in MODEL.read_text(encoding="utf-8").splitlines()]
    assert lines[:6] == ["nep4_charge1 2 H O", "cutoff 4 4 39 39", "n_max 4 4",
                         "basis_size 8 8", "l_max 4 2 0", "ANN 30 0"]
    values = lines[6:]
    assert len(values) == 2372
    result = []
    offset = 0
    for _ in range(2):
        for _ in range(30):
            row = values[offset:offset + 30]
            for group in range(6):
                chunk = row[group * 5:group * 5 + 5]
                result.extend(chunk[:1] + ["0"] * pad + chunk[1:3] + ["0"] * pad + chunk[3:])
            offset += 30
        result.extend(values[offset:offset + 90])
        offset += 90
    result.extend(values[offset:offset + 2])
    offset += 2
    for _ in range(2):
        coeff = values[offset:offset + 180]
        zeros = ["0"] * (36 * pad)
        result.extend(coeff[:36] + zeros + coeff[36:108] + zeros + coeff[108:])
        offset += 180
    for group in range(6):
        chunk = values[offset + group * 5:offset + group * 5 + 5]
        result.extend(chunk[:1] + ["1"] * pad + chunk[1:3] + ["1"] * pad + chunk[3:])
    assert offset + 30 == len(values)
    lines[2] = f"n_max {n_max} {n_max}"
    path.write_text("\n".join(lines[:6] + result) + "\n", encoding="utf-8")


def run(executable, work, axis, wpe, model=MODEL, terms=False):
    work.mkdir()
    shutil.copyfile(model, work / "nep.txt")
    (work / "model.xyz").write_text(water(), encoding="utf-8")
    warmup = ["potential nep.txt", "kspace pppm 0.5", "time_step 0.1",
              "ensemble nvt_nhc 300 300 100", "run 4"]
    field = ["0", "0", "0"]
    field["xyz".index(axis) if axis else 0] = str(FIELD)
    stage = ["ensemble nvt_nhc 300 300 100",
             f"compute_hnemd {INTERVAL} {' '.join(field)}"]
    if axis is None:
        lines = warmup + [f"hnemd_batch current {'wpe' if wpe else 'native'}"] + stage
        if wpe:
            lines.append("wpe_batch_check_interval 1")
    else:
        lines = warmup + stage
    if terms:
        lines.append("hnemd_terms on")
    lines.append(f"run {STEPS}")
    (work / "run.in").write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = subprocess.run([str(executable)], cwd=work, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=600)
    if result.returncode:
        raise AssertionError(f"GPUMD failed in {work}:\n{result.stdout}")
    if axis is None and wpe:
        assert "using 3 WPE force lanes (3 driven trajectories)" in result.stdout, result.stdout
        assert "cross-checks: first evaluation and every 1 evaluations" in result.stdout, result.stdout
    return result.stdout


def rows(path, columns=5):
    data = [[float(value) for value in line.split()]
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    assert len(data) == STEPS // INTERVAL, (path, len(data))
    assert all(len(row) == columns and all(math.isfinite(x) for x in row) for row in data), path
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--wpe", action="store_true")
    args = parser.parse_args()
    executable = args.executable.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="gpumd_qnep_hnemd_") as tmp:
        root = Path(tmp)
        batch = root / "batch"
        run(executable, batch, None, args.wpe)
        assert sorted(p.name for p in batch.glob("kappa_*.out")) == ["kappa_x.out", "kappa_y.out", "kappa_z.out"]
        if not args.wpe:
            compacts = []
            for n_max in (6, 8):
                compact = root / f"compact{n_max}"
                compact_file = root / f"compact{n_max}_nep.txt"
                compact_model(compact_file, n_max)
                run(executable, compact, None, False, compact_file)
                assert sorted(p.name for p in compact.glob("kappa_*.out")) == ["kappa_x.out", "kappa_y.out", "kappa_z.out"]
                compacts.append(compact)
                for axis in "xyz":
                    single_compact = root / f"compact{n_max}_{axis}"
                    run(executable, single_compact, axis, False, compact_file)
                    reference = rows(single_compact / "kappa.out")
                    actual = rows(compact / f"kappa_{axis}.out")
                    for col in range(5):
                        scale = max(1e-8, *(abs(row[col]) for row in reference), *(abs(row[col]) for row in actual))
                        for a, b in zip(reference, actual):
                            assert abs(a[col] - b[col]) <= 5e-4 * scale + 1e-8
            compact_terms = root / "compact_terms"
            run(executable, compact_terms, None, False, compact_file, terms=True)
            assert sorted(p.name for p in compact_terms.glob("kappa_*.out")) == [
                "kappa_terms_x.out", "kappa_terms_y.out", "kappa_terms_z.out",
                "kappa_x.out", "kappa_y.out", "kappa_z.out"]
            for axis in "xyz":
                terms = rows(compact_terms / f"kappa_terms_{axis}.out", 13)
                legacy = rows(compact_terms / f"kappa_{axis}.out")
                for i, (r, w) in enumerate(zip(terms, legacy), 1):
                    assert r[0] == i * INTERVAL
                    for d, value in enumerate((w[0] + w[1], w[2] + w[3], w[4])):
                        assert math.isclose(r[7+d], value, abs_tol=1e-10)
                        assert math.isclose(r[10+d], r[1+d] + r[4+d] + r[7+d], abs_tol=1e-10)
        for axis in "xyz":
            single = root / axis
            run(executable, single, axis, False)
            ref = rows(single / "kappa.out")
            outputs = [batch / f"kappa_{axis}.out"]
            if not args.wpe:
                outputs.extend(compact / f"kappa_{axis}.out" for compact in compacts)
            for output in outputs:
                actual = rows(output)
                for col in range(5):
                    scale = max(1e-8, *(abs(row[col]) for row in ref), *(abs(row[col]) for row in actual))
                    for step, (a, b) in enumerate(zip(ref, actual)):
                        assert abs(a[col] - b[col]) <= 5e-4 * scale + 1e-8, (output, step, col, a[col], b[col])
    print("qNEP HNEMD ordinary/batch GPU regression passed")


if __name__ == "__main__":
    main()
