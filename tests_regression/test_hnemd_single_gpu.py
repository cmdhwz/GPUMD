#!/usr/bin/env python3
"""GPU regression: python3 tests_regression/test_hnemd_single_gpu.py /path/to/gpumd-wpe [--wpe]."""

import argparse
import math
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "potentials/nep/Si_2022_NEP4_4body.txt"
STEPS = 204
# a/b/e share a wave: a/b share an SHC group, while e has different sampling.
# c has a different warmup; g disables SHC in the final, two-lane wave.
CASES = {
    "a": ("x", "7 0.0001 0 0", "1 100 0 8 20"),
    "b": ("y", "11 0 -0.0002 0", "1 100 1 11 25"),
    "c": ("z", "13 0 0 0.0003", "2 100 2 6 15"),
    "e": ("z", "19 0 0 -0.00025", "2 101 2 7 18"),
    "f": ("y", "23 0 0.00012 0", "1 100 1 9 22"),
    "g": ("x", "17 -0.00015 0 0", "off"),
}


def silicon(repeats, shift):
    a = 5.43
    basis = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0),
             (.25, .25, .25), (.25, .75, .75), (.75, .25, .75), (.75, .75, .25)]
    nx, ny, nz = repeats
    lines = [str(8 * nx * ny * nz),
             f'Lattice="{a * nx} 0 0 0 {a * ny} 0 0 0 {a * nz}" '
             'pbc="T T T" Properties=species:S:1:pos:R:3']
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                for x, y, z in basis:
                    lines.append(f"Si {a * (i + x) + shift:.10f} {a * (j + y):.10f} {a * (k + z):.10f}")
    return "\n".join(lines) + "\n"


def run(executable, work, names, wpe, changed=False):
    work.mkdir(parents=True)
    shutil.copyfile(MODEL, work / "nep.txt")
    for index, name in enumerate(CASES):
        if name not in names:
            continue
        case_dir = work / name
        case_dir.mkdir()
        repeats = (4, 5, 5) if name in ("c", "e") and not wpe else (5, 5, 5)
        (case_dir / "model.xyz").write_text(silicon(repeats, index * .003), encoding="utf-8")
    lines = [f"hnemd_batch 3 . single {'wpe' if wpe else 'native'}", "potential nep.txt",
             "velocity 300 seed 1234", "time_step 0.5", "ensemble nvt_lan 300 300 100", "dump_thermo 2"]
    if "b" in names:
        lines.append("batch_temperature b 270 330")
    if "c" in names:
        lines.append("batch_nvt c 8 50")
    lines += ["run 6", "ensemble nvt_nhc 300 300 100",
              "compute_hnemd 7 0.0001 0 0", "compute_shc 1 100 0 8 20"]
    if wpe:
        lines.append("wpe_batch_check_interval 0")
    for name in names:
        _, drive, shc = CASES[name]
        if name == "a":
            if changed:
                lines.append("batch_hnemd a 7 0.0004 0 0")
            continue
        lines += [f"batch_hnemd {name} {drive}", f"batch_shc {name} {shc}"]
    lines.append(f"run {STEPS}")
    (work / "run.in").write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = subprocess.run([str(executable)], cwd=work, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=1200)
    if result.returncode:
        raise AssertionError(f"GPUMD failed in {work}:\n{result.stdout}")
    for name in names:
        thermo = (work / name / "thermo.out").read_text(encoding="utf-8").splitlines()
        rows = [line for line in thermo if line.strip() and not line.lstrip().startswith("#")]
        expected = 4 if name == "c" else 3
        assert len(rows) == expected, (work, name, len(rows), expected)


def read_rows(path, count, columns):
    rows = [[float(value) for value in line.split()]
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    assert len(rows) == count, (path, len(rows), count)
    assert all(len(row) == columns and all(math.isfinite(v) for v in row) for row in rows), path
    return rows


def compare(left, right, count, columns, tolerance):
    a, b = read_rows(left, count, columns), read_rows(right, count, columns)
    # Compare against each column's own overall scale, including near-zero entries.
    for col in range(columns):
        scale = max(max(abs(row[col]) for row in a), max(abs(row[col]) for row in b), 1e-300)
        for index, (x, y) in enumerate(zip(a, b)):
            assert abs(x[col] - y[col]) <= tolerance * scale, (left, right, index, col, x[col], y[col], scale)


def check_pair(reference, actual, name):
    axis, drive, shc = CASES[name]
    interval = int(drive.split()[0])
    compare(reference / name / f"kappa_{axis}.out", actual / name / f"kappa_{axis}.out",
            STEPS // interval, 5, 2e-4)
    shc_path = actual / name / f"shc_{axis}.out"
    if shc == "off":
        assert not list((actual / name).glob("shc_*.out")), name
    else:
        sample, nc, direction, nw, maximum = shc.split()
        rows = 2 * int(nc) - 1 + int(nw)
        assert f"# compute_shc {shc}" in shc_path.read_text(encoding="utf-8"), shc_path
        compare(reference / name / f"shc_{axis}.out", shc_path, rows, 3, 5e-4)
    assert sorted(p.name for p in (actual / name).glob("kappa_*.out")) == [f"kappa_{axis}.out"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--wpe", action="store_true")
    args = parser.parse_args()
    executable = args.executable.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="gpumd_hnemd_single_") as tmp:
        root = Path(tmp)
        batch = root / "batch"
        run(executable, batch, list(CASES), args.wpe)
        for name in CASES:
            single = root / f"single_{name}"
            run(executable, single, [name], args.wpe)
            check_pair(single, batch, name)
        changed = root / "changed"
        run(executable, changed, list(CASES), args.wpe, changed=True)
        for name in "bcefg":
            check_pair(batch, changed, name)
        old = read_rows(batch / "a/kappa_x.out", STEPS // 7, 5)
        new = read_rows(changed / "a/kappa_x.out", STEPS // 7, 5)
        assert any(x != y for ra, rb in zip(old, new) for x, y in zip(ra, rb)), "changed drive had no effect"
    print("HNEMD single-direction batch GPU regression passed")


if __name__ == "__main__":
    main()
