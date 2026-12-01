#!/usr/bin/env python3
"""Run on a GPU server: python test_nvt_batch_gpu.py /path/to/gpumd-wpe.

Compares three one-lane batch runs with one three-lane run, using the same
trajectory IDs and seed. All inputs and outputs live in a temporary directory.
"""
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


STEPS = 4
MODEL = Path(__file__).resolve().parent / "fixtures/models/active_nep4_full.txt"
CELLS = [
    [20, 0, 0, 0, 20, 0, 0, 0, 20],
    [21, 0, 0, 2, 20, 0, 0, 1, 22],
    [22, 0, 0, 0, 21, 0, 0, 0, 19],
]
SPECIES = ["C", "H", "C", "H"]
MASSES = [[13.5, 2.0, 12.011, 1.008], [12.011, 1.008, 12.011, 1.008],
          [12.011, 1.008, 12.011, 1.008]]


def frame(index):
    cell = " ".join(map(str, CELLS[index]))
    velocity = index != 1
    properties = "species:S:1:pos:R:3"
    if index != 1:
        properties += ":mass:R:1"
    if velocity:
        properties += ":vel:R:3"
    lines = ["4", f'Lattice="{cell}" pbc="T T T" Properties={properties}']
    # The first C-H pair crosses the b face. Reusing another lane's tilted
    # lattice changes its minimum-image displacement.
    fractional = [(0.15, 0.03, 0.15), (0.15, 0.975, 0.15),
                  (0.35, 0.35, 0.35), (0.40, 0.35, 0.35)]
    positions = [
        [sum(s[j] * CELLS[index][3 * j + d] for j in range(3)) for d in range(3)]
        for s in fractional
    ]
    for i, (symbol, position) in enumerate(zip(SPECIES, positions)):
        row = f'{symbol} {" ".join(map(str, position))}'
        if index != 1:
            row += f" {MASSES[index][i]}"
        if velocity:
            row += f" {0.001 * (i + 1)} {-0.0005 * (i + 1)} 0.0003"
        lines.append(row)
    return "\n".join(lines) + "\n"


def run(executable, work, batch, source):
    (work / "run.in").write_text(
        f"nvt_batch {batch} {source}\npotential nep.txt\nvelocity 300 seed 12345\n"
        "time_step 0.1\nensemble nvt_lan 300 300 100\n"
        "dump_xyz 1 trajectory.xyz mass velocity force precision double\n"
        "dump_xyz 1 snap*\ndump_xyz 1 snap1*\n"
        "dump_thermo 1\ndump_restart 1\n"
        f"run {STEPS}\n", encoding="utf-8")
    result = subprocess.run([str(executable)], cwd=work, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=180)
    if result.returncode:
        raise AssertionError(f"GPUMD failed in {work}:\n{result.stdout}")
    return result.stdout


def xyz(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    result = []
    pos = 0
    while pos < len(lines):
        count = int(lines[pos])
        header = lines[pos + 1]
        match = re.search(r'Lattice="([^"]+)"', header, re.IGNORECASE)
        assert match, (path, header)
        cell = list(map(float, match.group(1).split()))
        rows = [line.split() for line in lines[pos + 2:pos + 2 + count]]
        assert len(rows) == count, path
        result.append((cell, rows))
        pos += count + 2
    return result


def close(a, b, label):
    assert math.isfinite(a) and math.isfinite(b), (label, a, b)
    assert math.isclose(a, b, rel_tol=2e-4, abs_tol=2e-5), (label, a, b)


def compare_xyz(reference, actual, index, expected_frames):
    left, right = xyz(reference), xyz(actual)
    assert len(left) == len(right) == expected_frames, (reference, actual, len(left), len(right))
    for (cell_a, rows_a), (cell_b, rows_b) in zip(left, right):
        assert len(cell_a) == len(cell_b) == 9
        for a, b, expected in zip(cell_a, cell_b, CELLS[index]):
            close(a, expected, str(reference)); close(b, expected, str(actual))
        assert len(rows_a) == len(rows_b) == len(SPECIES)
        for i, (row_a, row_b) in enumerate(zip(rows_a, rows_b)):
            assert row_a[0] == row_b[0] == SPECIES[i]
            assert len(row_a) == len(row_b) and len(row_a) in (8, 11)
            close(float(row_a[4]), MASSES[index][i], str(reference))
            close(float(row_b[4]), MASSES[index][i], str(actual))
            for a, b in zip(row_a[1:], row_b[1:]):
                close(float(a), float(b), f"{reference} vs {actual}")


def compare_thermo(reference, actual):
    def data_rows(path):
        return [list(map(float, line.split())) for line in path.read_text().splitlines()
                if line.strip() and not line.lstrip().startswith("#")]
    left, right = data_rows(reference), data_rows(actual)
    assert len(left) == len(right) == STEPS, (reference, actual)
    for row_a, row_b in zip(left, right):
        assert len(row_a) == len(row_b) and len(row_a) >= 9
        for a, b in zip(row_a, row_b):
            close(a, b, f"{reference} vs {actual}")


def check_restart_velocity(executable, work, restart):
    source = work / "continuation.xyz"
    shutil.copyfile(restart, source)
    before = xyz(source)[0][1]
    assert any(abs(float(value)) > 1e-6 for row in before for value in row[5:8])
    (work / "run.in").write_text(
        "nvt_batch 1 continuation.xyz\npotential nep.txt\n"
        "time_step 1e-10\nensemble nvt_lan 300 300 1e20\n"
        "dump_restart 1\nrun 1\n", encoding="utf-8")
    result = subprocess.run([str(executable)], cwd=work, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=180)
    if result.returncode:
        raise AssertionError(f"Restart continuation failed:\n{result.stdout}")
    after = xyz(work / "continuation.xyz.frames/frame_000001/restart.xyz")[0][1]
    assert len(before) == len(after) == len(SPECIES)
    for original, continued in zip(before, after):
        assert len(original) >= 8 and len(continued) >= 8
        assert original[0] == continued[0]
        for a, b in zip(original[4:8], continued[4:8]):
            assert math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-8), (a, b)


def check_rejected_outputs(executable, work):
    for commands, steps in (("dump_thermo 1\ndump_thermo 2", 1),
                            ("dump_restart 1\ndump_restart 2", 1),
                            ("dump_xyz 1 a.xyz\ndump_xyz 2 a.xyz", 1),
                            ("dump_xyz 1 part*\ndump_xyz 2 part1", 1),
                            ("dump_xyz 1 snap*\ndump_xyz 1 snap1*", 11)):
        (work / "run.in").write_text(
            "nvt_batch 1 input.xyz\npotential nep.txt\n"
            "ensemble nvt_lan 300 300 100\n" + commands + f"\nrun {steps}\n", encoding="utf-8")
        result = subprocess.run([str(executable)], cwd=work, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=180)
        assert result.returncode != 0, (commands, result.stdout)
        assert "nvt_batch output" in result.stdout, (commands, result.stdout)


def check_directory_alias(executable, work, cases):
    alias = cases / "alias"
    try:
        alias.symlink_to("case_1", target_is_directory=True)
    except (OSError, NotImplementedError):
        return
    (work / "run.in").write_text(
        "nvt_batch 1 cases\npotential nep.txt\n"
        "ensemble nvt_lan 300 300 100\ndump_restart 1\nrun 1\n", encoding="utf-8")
    result = subprocess.run([str(executable)], cwd=work, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=180)
    assert result.returncode != 0 and "same directory" in result.stdout, result.stdout


def main():
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {sys.argv[0]} /path/to/gpumd-wpe")
    executable = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="gpumd_nvt_batch_") as tmp:
        root = Path(tmp)
        baseline, batch = root / "baseline", root / "batch"
        baseline.mkdir(); batch.mkdir()
        for work in (baseline, batch):
            shutil.copyfile(MODEL, work / "nep.txt")
        cases = baseline / "cases"
        cases.mkdir()
        frames = []
        for i in range(3):
            case = cases / f"case_{i + 1}"
            case.mkdir()
            frames.append(frame(i))
            (case / "model.xyz").write_text(frames[-1], encoding="utf-8")
        (batch / "input.xyz").write_text("".join(frames), encoding="utf-8")
        run(executable, baseline, 1, "cases")
        log = run(executable, batch, 3, "input.xyz")
        assert "initial WPE force, potential and atomic virial checked for 3 trajectories" in log, log
        for i in range(3):
            ref = cases / f"case_{i + 1}"
            out = batch / "input.xyz.frames" / f"frame_{i + 1:06d}"
            assert (ref / "model.xyz").read_text(encoding="utf-8") == frames[i]
            compare_xyz(ref / "trajectory.xyz", out / "trajectory.xyz", i, STEPS)
            compare_xyz(ref / "restart.xyz", out / "restart.xyz", i, 1)
            compare_thermo(ref / "thermo.out", out / "thermo.out")
        assert (batch / "input.xyz").read_text(encoding="utf-8") == "".join(frames)
        check_restart_velocity(executable, batch,
                               batch / "input.xyz.frames/frame_000001/restart.xyz")
        check_rejected_outputs(executable, batch)
        check_directory_alias(executable, baseline, cases)
    print("PASS: nvt_batch single-lane and three-lane GPU regression")


if __name__ == "__main__":
    main()
