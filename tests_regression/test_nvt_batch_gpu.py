#!/usr/bin/env python3
"""Run on a GPU server: python3 test_nvt_batch_gpu.py /path/to/gpumd[-wpe].

Compares one-lane batch runs against multi-lane batch runs for:
1. Heterogeneous cells and masses (nep4).
2. Cell-only differences with ZBL (nep4_zbl) and homogeneous WPE queue check.
3. Heterogeneous atom counts, species orders, and triclinic cells (nep4).
4. Heterogeneous qNEP (nep4_charge2 and nep4_charge1) with kspace pppm and kspace ewald,
   including multi-mesh PPPM concurrency and cross-trajectory perturbation isolation.
"""
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


STEPS = 4
ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL = Path(__file__).resolve().parent / "fixtures/models/active_nep4_full.txt"
QNEP_MODELS = ROOT_DIR / "tests_pytest/fixtures/models"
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


def make_frame(cell, species_list, fractional_coords, velocities=None, masses=None):
    cell_str = " ".join(map(str, cell))
    properties = "species:S:1:pos:R:3"
    if masses is not None:
        properties += ":mass:R:1"
    if velocities is not None:
        properties += ":vel:R:3"
    lines = [str(len(species_list)), f'Lattice="{cell_str}" pbc="T T T" Properties={properties}']
    for i, (sym, s) in enumerate(zip(species_list, fractional_coords)):
        pos = [sum(s[j] * cell[3 * j + d] for j in range(3)) for d in range(3)]
        row = f'{sym} {pos[0]:.10f} {pos[1]:.10f} {pos[2]:.10f}'
        if masses is not None:
            row += f" {masses[i]}"
        if velocities is not None:
            row += f" {velocities[i][0]} {velocities[i][1]} {velocities[i][2]}"
        lines.append(row)
    return "\n".join(lines) + "\n"


def run(executable, work, batch, source, extra_lines=(), steps=STEPS, sparse=False, thermo_only=False):
    extra = "\n".join(extra_lines)
    if extra:
        extra += "\n"
    (work / "run.in").write_text(
        f"nvt_batch {batch} {source}\npotential nep.txt\nvelocity 300 seed 12345\n"
        f"{extra}"
        "time_step 0.1\nensemble nvt_lan 300 300 100\n"
        + ("" if thermo_only else (
            "dump_xyz 3 sparse.xyz mass velocity force potential virial precision double\n"
            if sparse else
            "dump_xyz 1 trajectory.xyz mass velocity force potential virial precision double\n"
            "dump_xyz 1 snap*\ndump_xyz 1 snap1*\n"))
        + ("dump_thermo 4\n" if sparse else "dump_thermo 1\n")
        + ("" if thermo_only else "dump_restart 1\n")
        + f"run {steps}\n", encoding="utf-8")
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


def close(a, b, label, rel_tol=2e-4, abs_tol=2e-5):
    assert math.isfinite(a) and math.isfinite(b), (label, a, b)
    assert math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol), (label, a, b)


def compare_xyz(reference, actual, expected_frames, expected_cell=None,
                expected_species=None, expected_masses=None, rel_tol=2e-4, abs_tol=2e-5,
                expected_columns=(8, 21)):
    left, right = xyz(reference), xyz(actual)
    assert len(left) == len(right) == expected_frames, (reference, actual, len(left), len(right))
    for (cell_a, rows_a), (cell_b, rows_b) in zip(left, right):
        assert len(cell_a) == len(cell_b) == 9
        if expected_cell is not None:
            for a, b, expected in zip(cell_a, cell_b, expected_cell):
                close(a, expected, str(reference), rel_tol, abs_tol)
                close(b, expected, str(actual), rel_tol, abs_tol)
        else:
            for a, b in zip(cell_a, cell_b):
                close(a, b, f"{reference} vs {actual} cell", rel_tol, abs_tol)
        assert len(rows_a) == len(rows_b), (reference, actual, len(rows_a), len(rows_b))
        if expected_species is not None:
            assert len(rows_a) == len(expected_species)
        for i, (row_a, row_b) in enumerate(zip(rows_a, rows_b)):
            assert row_a[0] == row_b[0]
            if expected_species is not None:
                assert row_a[0] == expected_species[i]
            assert len(row_a) == len(row_b) and len(row_a) in expected_columns
            if expected_masses is not None:
                close(float(row_a[4]), expected_masses[i], str(reference), rel_tol, abs_tol)
                close(float(row_b[4]), expected_masses[i], str(actual), rel_tol, abs_tol)
            for a, b in zip(row_a[1:], row_b[1:]):
                close(float(a), float(b), f"{reference} vs {actual}", rel_tol, abs_tol)


def compare_thermo(reference, actual, rel_tol=2e-4, abs_tol=2e-5, steps=STEPS):
    def data_rows(path):
        return [list(map(float, line.split())) for line in path.read_text().splitlines()
                if line.strip() and not line.lstrip().startswith("#")]
    left, right = data_rows(reference), data_rows(actual)
    assert len(left) == len(right) == steps, (reference, actual)
    for row_a, row_b in zip(left, right):
        assert len(row_a) == len(row_b) and len(row_a) >= 9
        for a, b in zip(row_a, row_b):
            close(a, b, f"{reference} vs {actual}", rel_tol, abs_tol)


def check_cell_only_change(executable, root, is_wpe):
    lines = frame(0).splitlines()
    atom = lines[3].split()
    atom[2] = "19.95"
    lines[3] = " ".join(atom)
    a = "\n".join(lines) + "\n"
    cell = " ".join(map(str, CELLS[1]))
    c = re.sub(r'Lattice="[^"]+"', f'Lattice="{cell}"', a, count=1)
    for label, frames, width in (("single", a + c, 1), ("AC", a + c, 2), ("AA", a + a, 2)):
        work = root / label
        work.mkdir()
        model = MODEL.read_text(encoding="utf-8").splitlines()
        assert model[0].split()[0] == "nep4"
        model[0] = model[0].replace("nep4", "nep4_zbl", 1)
        model.insert(1, "zbl 1.25 2.5 0.7")
        (work / "nep.txt").write_text("\n".join(model) + "\n", encoding="utf-8")
        (work / "cells.xyz").write_text(frames, encoding="utf-8")
        log = run(executable, work, width, "cells.xyz")
        if label == "AA" and is_wpe:
            assert "requesting 2 WPE PIMD force lanes" in log, log
        if label == "AC":
            assert "native GPUMD batch force evaluation" in log, log
            for i, expected in enumerate((CELLS[0], CELLS[1]), 1):
                path = Path("cells.xyz.frames") / f"frame_{i:06d}" / "trajectory.xyz"
                compare_xyz(root / "single" / path, work / path, STEPS, expected, SPECIES, MASSES[0])


def check_heterogeneous_sizes_nep4(executable, root):
    test_dir = root / "het_sizes_nep4"
    single_dir, batch_dir = test_dir / "single", test_dir / "batch"
    single_dir.mkdir(parents=True)
    batch_dir.mkdir(parents=True)
    for work in (single_dir, batch_dir):
        shutil.copyfile(MODEL, work / "nep.txt")
    frames = [
        make_frame(CELLS[0], ["C", "H", "C", "H"],
                   [(0.15, 0.03, 0.15), (0.15, 0.975, 0.15), (0.35, 0.35, 0.35), (0.40, 0.35, 0.35)]),
        make_frame(CELLS[1], ["H", "C", "C", "H", "C", "H"],
                   [(0.10, 0.10, 0.10), (0.22, 0.18, 0.12), (0.40, 0.35, 0.30),
                    (0.55, 0.60, 0.50), (0.72, 0.75, 0.70), (0.85, 0.85, 0.85)]),
        make_frame(CELLS[2], ["C", "C", "H", "H", "C", "H", "C", "H"],
                   [(0.08, 0.10, 0.12), (0.18, 0.22, 0.18), (0.30, 0.32, 0.30), (0.42, 0.40, 0.45),
                    (0.55, 0.52, 0.58), (0.68, 0.65, 0.62), (0.78, 0.80, 0.75), (0.90, 0.90, 0.88)]),
    ]
    (single_dir / "input.xyz").write_text("".join(frames), encoding="utf-8")
    (batch_dir / "input.xyz").write_text("".join(frames), encoding="utf-8")
    run(executable, single_dir, 1, "input.xyz")
    log = run(executable, batch_dir, 3, "input.xyz")
    assert "native GPUMD batch force evaluation" in log, log
    for i in range(3):
        ref = single_dir / "input.xyz.frames" / f"frame_{i + 1:06d}"
        out = batch_dir / "input.xyz.frames" / f"frame_{i + 1:06d}"
        compare_xyz(ref / "trajectory.xyz", out / "trajectory.xyz", STEPS)
        compare_xyz(ref / "restart.xyz", out / "restart.xyz", 1)
        compare_thermo(ref / "thermo.out", out / "thermo.out")


def write_qnep_model(path, mode):
    model = QNEP_MODELS / f"qnep_mode{mode}_water.txt"
    assert model.is_file(), f"Required qNEP fixture missing: {model}"
    assert model.read_text(encoding="utf-8").splitlines()[0].split()[0] == f"nep4_charge{mode}"
    shutil.copyfile(model, path)


def qnep_frames(small=False):
    # In the large case every box exceeds both models' small-box thresholds.
    # The first two have matching meshes; atom counts and species orders vary.
    frames = [
        make_frame([30, 0, 0, 0, 30, 0, 0, 0, 30], ["H", "O", "H", "O"],
                   [(0.12, 0.15, 0.18), (0.152, 0.15, 0.18), (0.58, 0.60, 0.62), (0.80, 0.78, 0.82)]),
        make_frame([30, 0, 0, 0, 30, 0, 0, 0, 30], ["O", "H", "O", "H", "O", "H"],
                   [(0.10, 0.20, 0.15), (0.28, 0.35, 0.30), (0.45, 0.50, 0.48),
                    (0.62, 0.68, 0.65), (0.78, 0.82, 0.80), (0.92, 0.12, 0.90)]),
        make_frame([34, 0, 0, 3, 32, 0, 0, 2, 35], ["H", "O", "O", "H", "H", "O", "H", "H"],
                   [(0.08, 0.12, 0.10), (0.108, 0.12, 0.10), (0.36, 0.38, 0.34), (0.50, 0.52, 0.48),
                    (0.64, 0.60, 0.62), (0.76, 0.74, 0.78), (0.88, 0.86, 0.88), (0.15, 0.80, 0.40)]),
        make_frame([30, 0, 0, 1, 36, 0, 0, 0, 31], ["O", "O", "H", "H", "O", "H"],
                   [(0.14, 0.14, 0.16), (0.32, 0.28, 0.30), (0.48, 0.46, 0.50),
                    (0.65, 0.62, 0.66), (0.80, 0.78, 0.82), (0.25, 0.72, 0.20)]),
    ]
    if small:
        # Only lane 2 is small, while the other lanes retain their original boxes.
        lines = frames[2].splitlines()
        lines[1] = re.sub(r'Lattice="[^"]+"', 'Lattice="12 0 0 1 11 0 0 1 12"', lines[1], count=1)
        for i in range(2, len(lines)):
            row = lines[i].split()
            row[1:4] = [str(float(value) * 0.34) for value in row[1:4]]
            lines[i] = " ".join(row)
        first, second = lines[2].split(), lines[3].split()
        second[1:4] = [str(float(first[1]) + 0.95), first[2], first[3]]
        lines[3] = " ".join(second)
        frames[2] = "\n".join(lines) + "\n"
    return frames


def check_heterogeneous_qnep(executable, root, mode, kspace_cmd, label, small):
    test_dir = root / f"qnep_{label}"
    single_dir, batch_dir = test_dir / "single", test_dir / "batch"
    single_dir.mkdir(parents=True)
    batch_dir.mkdir(parents=True)
    for work in (single_dir, batch_dir):
        write_qnep_model(work / "nep.txt", mode)
    frames = qnep_frames(small)
    (single_dir / "input.xyz").write_text("".join(frames), encoding="utf-8")
    (batch_dir / "input.xyz").write_text("".join(frames), encoding="utf-8")
    steps = 12
    run(executable, single_dir, 1, "input.xyz", extra_lines=(kspace_cmd,), steps=steps, sparse=True)
    log = run(executable, batch_dir, 3, "input.xyz", extra_lines=(kspace_cmd,), steps=steps, sparse=True)
    assert "native GPUMD batch force evaluation" in log, log
    for i in range(4):
        ref = single_dir / "input.xyz.frames" / f"frame_{i + 1:06d}"
        out = batch_dir / "input.xyz.frames" / f"frame_{i + 1:06d}"
        compare_xyz(ref / "sparse.xyz", out / "sparse.xyz", steps // 3, rel_tol=5e-4, abs_tol=1e-4)
        compare_xyz(ref / "restart.xyz", out / "restart.xyz", 1, rel_tol=5e-4, abs_tol=1e-4)
        compare_thermo(ref / "thermo.out", out / "thermo.out", rel_tol=5e-4, abs_tol=1e-4, steps=steps // 4)

    for change in ("positions", "cell"):
        pert_dir = test_dir / change
        pert_dir.mkdir()
        write_qnep_model(pert_dir / "nep.txt", mode)
        pert_frames = list(frames)
        if change == "positions":
            lines = pert_frames[2].splitlines()
            row = lines[2].split()
            row[1] = str(float(row[1]) + 0.1)
            lines[2] = " ".join(row)
            pert_frames[2] = "\n".join(lines) + "\n"
        else:
            cell = 'Lattice="13 0 0 1 12 0 0 1 13"' if small else 'Lattice="37 0 0 4 34 0 0 1 36"'
            pert_frames[2] = re.sub(r'Lattice="[^"]+"',
                                    cell,
                                    pert_frames[2], count=1)
        assert pert_frames[2] != frames[2]
        (pert_dir / "input.xyz").write_text("".join(pert_frames), encoding="utf-8")
        run(executable, pert_dir, 3, "input.xyz", extra_lines=(kspace_cmd,), steps=steps, sparse=True)
        target = Path("input.xyz.frames/frame_000003/sparse.xyz")
        original, changed = xyz(batch_dir / target), xyz(pert_dir / target)
        assert max(abs(float(a[j]) - float(b[j]))
                   for (_, rows_a), (_, rows_b) in zip(original, changed)
                   for a, b in zip(rows_a, rows_b) for j in range(8, 11)) > 1e-9, change
        for i in (0, 1, 3):
            ref = batch_dir / "input.xyz.frames" / f"frame_{i + 1:06d}"
            out = pert_dir / "input.xyz.frames" / f"frame_{i + 1:06d}"
            compare_xyz(ref / "sparse.xyz", out / "sparse.xyz", steps // 3, rel_tol=1e-7, abs_tol=1e-7)
            compare_thermo(ref / "thermo.out", out / "thermo.out", rel_tol=1e-7, abs_tol=1e-7, steps=steps // 4)


def check_qnep_thermo_only(executable, root):
    test_dir = root / "qnep_thermo_only"
    single, batch = test_dir / "single", test_dir / "batch"
    for work in (single, batch):
        work.mkdir(parents=True)
        write_qnep_model(work / "nep.txt", 2)
        (work / "input.xyz").write_text("".join(qnep_frames()), encoding="utf-8")
    run(executable, single, 1, "input.xyz", extra_lines=("kspace pppm 0.5",), steps=12, thermo_only=True)
    log = run(executable, batch, 3, "input.xyz", extra_lines=("kspace pppm 0.5",), steps=12, thermo_only=True)
    assert "native GPUMD batch force evaluation" in log, log
    for i in range(4):
        path = Path("input.xyz.frames") / f"frame_{i + 1:06d}" / "thermo.out"
        compare_thermo(single / path, batch / path, rel_tol=5e-4, abs_tol=1e-4, steps=12)


def check_qnep_neighbor_rebuild(executable, root, long_active=False):
    # Lane 1 enters the cutoff from outside the original candidate list.
    frames = [
        make_frame([32, 0, 0, 0, 32, 0, 0, 0, 32], ["H", "H", "H"],
                   [(0.17, 0.17, 0.17), (0.5, 0.5, 0.5), (0.83, 0.83, 0.83)],
                   velocities=[(0, 0, 0)] * 3),
        make_frame([30, 0, 0, 0, 30, 0, 0, 0, 30], ["H", "H"],
                   [(0.2, 0.5, 0.5), (0.438333333333, 0.5, 0.5)],
                   velocities=[(0.02, 0, 0), (-0.02, 0, 0)]),
    ]
    if long_active:
        frames[1] = make_frame([30, 0, 0, 0, 30, 0, 0, 0, 30], ["H"] * 4,
            [(0.2, 0.5, 0.5), (0.438333333333, 0.5, 0.5),
             (0.7, 0.1, 0.2), (0.9, 0.8, 0.1)],
            velocities=[(0.02, 0, 0), (-0.02, 0, 0), (0, 0, 0), (0, 0, 0)])
    test_dir = root / ("qnep_neighbor_rebuild_long" if long_active else "qnep_neighbor_rebuild")
    single, batch = test_dir / "single", test_dir / "batch"
    for work, width in ((single, 1), (batch, 2)):
        work.mkdir(parents=True)
        write_qnep_model(work / "nep.txt", 2)
        (work / "input.xyz").write_text("".join(frames), encoding="utf-8")
        (work / "run.in").write_text(
            f"nvt_batch {width} input.xyz native\npotential nep.txt\n"
            "velocity 1 seed 12345\nkspace pppm 0.5\n"
            "time_step 1\nensemble nvt_lan 1 1 1e10\n"
            "dump_xyz 10 trajectory.xyz mass velocity force potential virial precision double\n"
            "dump_thermo 10\nrun 100\n", encoding="utf-8")
        result = subprocess.run([str(executable)], cwd=work, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=180)
        assert result.returncode == 0, result.stdout
        if width == 2:
            assert "native GPUMD batch force evaluation" in result.stdout, result.stdout
    for i in range(2):
        directory = Path("input.xyz.frames") / f"frame_{i + 1:06d}"
        compare_xyz(single / directory / "trajectory.xyz", batch / directory / "trajectory.xyz",
                    10, rel_tol=5e-4, abs_tol=1e-4)
        compare_thermo(single / directory / "thermo.out", batch / directory / "thermo.out",
                       rel_tol=5e-4, abs_tol=1e-4, steps=10)
    initial = xyz(batch / "input.xyz")[1][1]
    moving = xyz(batch / "input.xyz.frames/frame_000002/trajectory.xyz")
    distance = lambda rows: math.dist(*[list(map(float, row[1:4])) for row in rows[:2]])
    assert distance(initial) > 7.0
    reference_frames = xyz(single / "input.xyz.frames/frame_000002/trajectory.xyz")
    candidates = []
    crossed = False
    for i, (_, rows) in enumerate(reference_frames):
        crossed |= any(math.dist(list(map(float, row[1:4])), list(map(float, start[1:4]))) > 0.5
                       for row, start in zip(rows, initial))
        if crossed and distance(rows) < 6.0:
            candidates.append(i)
    assert candidates, "No sampled configuration entered the cutoff after crossing half the skin"
    index = max(candidates, key=lambda i: max(abs(float(row[j]))
                                              for row in reference_frames[i][1] for j in range(8, 11)))
    reference = reference_frames[index][1]
    reference_force = [float(row[j]) for row in reference for j in range(8, 11)]
    batch_force = [float(row[j]) for row in moving[index][1] for j in range(8, 11)]
    signal = max(map(abs, reference_force))
    assert signal > 1e-3, signal
    assert max(abs(a - b) for a, b in zip(reference_force, batch_force)) < 0.1 * signal
    stationary = xyz(batch / "input.xyz.frames/frame_000001/trajectory.xyz")[-1][1]
    for row, initial in zip(stationary, (5.44, 16.0, 26.56)):
        assert abs(float(row[1]) - initial) < 0.05, row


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


def check_netcdf(executable, root, frames):
    try:
        from netCDF4 import Dataset
    except ImportError:
        print("SKIP: NetCDF batch test requires Python netCDF4")
        return
    work = root / "netcdf"
    work.mkdir()
    shutil.copyfile(MODEL, work / "nep.txt")
    (work / "input.xyz").write_text("".join(frames), encoding="utf-8")
    (work / "run.in").write_text(
        "nvt_batch 3 input.xyz\npotential nep.txt\nvelocity 300 seed 12345\n"
        "time_step 0.1\nensemble nvt_lan 300 300 100\n"
        "dump_netcdf 1 trajectory.nc precision double\nrun 2\n", encoding="utf-8")
    result = subprocess.run([str(executable)], cwd=work, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=180)
    if result.returncode and "available only when USE_NETCDF" in result.stdout:
        print("SKIP: GPUMD built without NetCDF")
        return
    assert result.returncode == 0, result.stdout
    for i in range(3):
        path = work / "input.xyz.frames" / f"frame_{i + 1:06d}" / "trajectory.nc"
        with Dataset(path) as data:
            assert data.variables["coordinates"].shape == (2, 4, 3)
            assert data.variables["type"].shape == (2, 4)
            assert math.isclose(float(data.variables["cell_lengths"][0, 0]), CELLS[i][0], abs_tol=1e-6)

def check_progress(executable, root, frames):
    work = root / "progress"
    work.mkdir()
    shutil.copyfile(MODEL, work / "nep.txt")
    (work / "input.xyz").write_text("".join(frames), encoding="utf-8")
    (work / "run.in").write_text(
        "nvt_batch 2 input.xyz\npotential nep.txt\nvelocity 300 seed 12345\n"
        "time_step 0.1\nensemble nvt_lan 300 300 100\nrun 2\n"
        "ensemble nvt_lan 300 300 100\nrun 1\n", encoding="utf-8")
    result = subprocess.run([str(executable)], cwd=work, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=180)
    assert result.returncode == 0, result.stdout
    pattern = (r"\[nvt_batch\] batch (\d)/(\d) \| stage (\d)/(\d) \| "
               r"step (\d+)/(\d+) \| overall ([\d.]+)% \| ETA (\d+:\d{2}:\d{2})")
    reports = re.findall(pattern, result.stdout)
    assert reports, result.stdout
    ends = [r for r in reports if r[4] == r[5]]
    assert [(r[0], r[2], float(r[6])) for r in ends] == [
        ("1", "1", 44.44), ("1", "2", 66.67),
        ("2", "1", 88.89), ("2", "2", 100.0)]
    assert all(float(r[6]) < 100 for r in reports[:-1])
    assert result.stdout.count("Use the NEP4 potential with ") == 1, result.stdout
    assert "    n_max_radial = " not in result.stdout


def main():
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {sys.argv[0]} /path/to/gpumd[-wpe]")
    executable = Path(sys.argv[1]).resolve(strict=True)
    is_wpe = "wpe" in executable.name.lower()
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
        assert "native GPUMD batch force evaluation" in log, log
        for i in range(3):
            ref = cases / f"case_{i + 1}"
            out = batch / "input.xyz.frames" / f"frame_{i + 1:06d}"
            assert (ref / "model.xyz").read_text(encoding="utf-8") == frames[i]
            compare_xyz(ref / "trajectory.xyz", out / "trajectory.xyz", STEPS, CELLS[i], SPECIES, MASSES[i])
            compare_xyz(ref / "restart.xyz", out / "restart.xyz", 1, CELLS[i], SPECIES, MASSES[i])
            compare_thermo(ref / "thermo.out", out / "thermo.out")
        assert (batch / "input.xyz").read_text(encoding="utf-8") == "".join(frames)
        check_restart_velocity(executable, batch,
                               batch / "input.xyz.frames/frame_000001/restart.xyz")
        check_progress(executable, root, frames)
        check_netcdf(executable, root, frames)
        check_rejected_outputs(executable, batch)
        check_directory_alias(executable, baseline, cases)
        check_cell_only_change(executable, root, is_wpe)
        check_heterogeneous_sizes_nep4(executable, root)
        for small in (False, True):
            for mode in (1, 2):
                for method, command in (("pppm", "kspace pppm 0.5"), ("ewald", "kspace ewald")):
                    label = f"charge{mode}_{method}_{'small' if small else 'large'}"
                    check_heterogeneous_qnep(executable, root, mode, command, label, small)
        if not is_wpe:
            check_qnep_thermo_only(executable, root)
            check_qnep_neighbor_rebuild(executable, root)
            check_qnep_neighbor_rebuild(executable, root, long_active=True)
    print("PASS: nvt_batch heterogeneous GPU regression")


if __name__ == "__main__":
    main()
