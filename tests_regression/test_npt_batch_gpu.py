"""GPU regression for independent classical NPT. Usage: test_npt_batch_gpu.py /path/to/gpumd-wpe."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from test_nvt_batch_gpu import QNEP_MODELS, compare_thermo, compare_xyz, qnep_frames, xyz


def with_velocities(frame):
    lines = frame.splitlines()
    lines[1] += ":vel:R:3"
    for i in range(2, len(lines)):
        lines[i] += f" {0.002 * (i - 3)} {-0.001 * i} 0.0007"
    return "\n".join(lines) + "\n"


def run(exe, work, frames, width, mode, method, pressure_lines=("", ""), expected_error=None):
    work.mkdir()
    shutil.copyfile(QNEP_MODELS / f"qnep_mode{mode}_water.txt", work / "nep.txt")
    outputs = []
    for i, frame in enumerate(frames):
        case = work / f"case_{i}" if width else work
        case.mkdir(exist_ok=True)
        (case / "model.xyz").write_text(frame)
        outputs.append(case)
    header = f"npt_batch {width} .\n" if width else ""
    # Explicit velocities are also used by the ordinary Berendsen reference.
    seed = "velocity 300 seed 41\n" if width else ""
    lines = [header + "potential nep.txt\nkspace pppm 0.5\n" + seed + "time_step 0.1\n"]
    # Expand the initially 30 A cell across the PPPM 60-point mesh boundary.
    for stage, pressure in enumerate((-3, 9)):
        lines.append(f"ensemble {method} 300 300 100 {pressure} {pressure} {pressure} 0 0 0 "
                     "100 100 100 100 100 100 50\n"
                     f"{pressure_lines[stage]}\n"
                     "dump_thermo 1\ndump_xyz 2 trajectory.xyz mass velocity force potential virial precision double\n"
                     f"dump_restart 4 backup_{stage}\nrun 4\n")
    (work / "run.in").write_text("".join(lines))
    proc = subprocess.run([str(exe)], cwd=work, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=180)
    if expected_error is not None:
        assert proc.returncode != 0 and expected_error in proc.stdout, proc.stdout
        assert all(not (case / "thermo.out").exists() for case in outputs)
        return
    assert proc.returncode == 0, (work, proc.stdout)
    if width == 2:
        assert "native GPUMD batch force evaluation" in proc.stdout
    for case in outputs:
        for stage in range(2):
            assert (case / f"backup_{stage}/restart_step_0000000004.xyz").is_file()
    return outputs


def compare(reference, actual, tolerance=1e-4):
    compare_thermo(reference / "thermo.out", actual / "thermo.out", steps=8,
                   rel_tol=5 * tolerance, abs_tol=tolerance)
    compare_xyz(reference / "trajectory.xyz", actual / "trajectory.xyz", 4,
                rel_tol=5 * tolerance, abs_tol=tolerance)
    compare_xyz(reference / "restart.xyz", actual / "restart.xyz", 1,
                rel_tol=5 * tolerance, abs_tol=tolerance)


def check_pressure_schedule(exe, root, frames):
    # Two different ramps in stage 1. Only the second case has an override in stage 2.
    for label, line, error in [
        ("unknown", "npt_pressure case_9 0 1", "Unknown npt_pressure case"),
        ("duplicate", "npt_pressure case_1 0 1\nnpt_pressure case_1 2 3", "Duplicate npt_pressure"),
        ("nan", "npt_pressure case_1 nan 1", "pressures must be finite"),
        ("arity", "npt_pressure case_1 0 1 2", "starting and stopping pressures"),
    ]:
        run(exe, root / label, frames, 1, 2, "npt_ber", ("", line), expected_error=error)

    stage1 = "npt_pressure case_1 3 2 1 .3 .2 .1 -3 -2 -1 -.3 -.2 -.1\nnpt_pressure case_0 0 12"
    stage2 = "npt_pressure case_1 -4 -4"
    outputs = run(exe, root / "pressure_cases", frames, 2, 2, "npt_ber", (stage1, stage2))
    serial = run(exe, root / "pressure_chunks", frames, 1, 2, "npt_ber", (stage1, stage2))
    for b, (out, ref) in enumerate(zip(outputs, serial)):
        compare(ref, out)
        old, _ = xyz(out / "model.xyz")[0]
        rows = [list(map(float, row.split())) for row in (out / "thermo.out").read_text().splitlines()
                if row.strip() and not row.lstrip().startswith("#")]
        assert len(rows) == 8
        for i, row in enumerate(rows):
            fraction = (i % 4) / 4
            if i < 4 and b == 1:
                target = [p * (1 - 2 * fraction) for p in (3, 2, 1, .3, .2, .1)]
            else:
                p = 12 * fraction if i < 4 else (-4 if b == 1 else 9)
                target = [p, p, p, 0, 0, 0]
            # Independent Berendsen reference, using the measured pre-rescale stress (GPa)
            # and the previous cell. thermo.out lists lattice vectors consecutively.
            scale = [(pressure - goal) / (3 * 50 * 100) for pressure, goal in zip(row[3:9], target)]
            xx, yy, zz, yz, xz, xy = scale
            mu = ((1 + xx, xy, xz), (xy, 1 + yy, yz), (xz, yz, 1 + zz))
            expected = [sum(mu[d][k] * old[3*a+k] for k in range(3)) for a in range(3) for d in range(3)]
            actual = row[9:18]
            assert max(abs(a-e) for a, e in zip(actual, expected)) < 1e-7, (b, i, actual, expected)
            old = actual

    # Change one case's pressure and keep the other case on exactly the same stochastic path.
    baseline = run(exe, root / "pressure_scr", frames, 2, 2, "npt_scr", (stage1, stage2))
    changed = run(exe, root / "pressure_scr_changed", frames, 2, 2, "npt_scr",
                  (stage1.replace("case_0 0 12", "case_0 20 4"), stage2))
    compare(baseline[1], changed[1], tolerance=1e-6)
    assert xyz(baseline[0] / "restart.xyz")[0][0] != xyz(changed[0] / "restart.xyz")[0][0]


def check_mixed_stages(exe, root, frames):
    # Pressure -> fixed cell -> pressure, with one thermostat schedule perturbed at a time.
    results = []
    for variant in ("shared", "equivalent", "change_npt", "change_nvt"):
        work = root / variant
        work.mkdir()
        shutil.copyfile(QNEP_MODELS / "qnep_mode2_water.txt", work / "nep.txt")
        for b, frame in enumerate(frames):
            case = work / f"case_{b}"
            case.mkdir()
            (case / "model.xyz").write_text(frame)
        lines = ["nvt_batch 2 .", "potential nep.txt", "kspace pppm 0.5",
                 "velocity 300 seed 41", "time_step 0.1"]
        for s, method in enumerate(("npt_scr", "nvt_lan", "npt_scr")):
            controls = "" if s == 1 else " 0 0 0 0 0 0 100 100 100 100 100 100 50"
            lines.append(f"ensemble {method} 300 350 100{controls}")
            if s != 1:
                lines.append(f"npt_pressure case_0 {s} {s + 1}")
            if variant != "shared":
                changed = (variant == "change_npt" and s == 0 or variant == "change_nvt" and s == 1)
                lines.append(f"batch_temperature case_0 300 {900 if changed else 350}")
            lines.extend(("dump_xyz 1 trajectory.xyz velocity force precision double", "run 4"))
        (work / "run.in").write_text("\n".join(lines) + "\n")
        subprocess.run([str(exe)], cwd=work, check=True, timeout=180)
        paths = [work / f"case_{b}" / "trajectory.xyz" for b in range(len(frames))]
        for path in paths:
            cells = [cell for cell, _ in xyz(path)]
            assert len(cells) == 12 and all(cell == cells[3] for cell in cells[4:8])
            assert cells[8] != cells[7]
        if results:
            compare_xyz(results[1], paths[1], 12, expected_columns=(10,))
            if variant == "equivalent":
                compare_xyz(results[0], paths[0], 12, expected_columns=(10,))
            else:
                assert xyz(results[0])[-1][1] != xyz(paths[0])[-1][1]
        else:
            results = paths


def check(exe, root):
    frames = [with_velocities(qnep_frames()[i]) for i in (0, 2)]
    check_pressure_schedule(exe, root, frames)
    check_mixed_stages(exe, root, frames)
    for mode in (1, 2):
        multi = run(exe, root / f"ber_{mode}", frames, 2, mode, "npt_ber")
        for i, output in enumerate(multi):
            single, = run(exe, root / f"ordinary_{mode}_{i}", [frames[i]], 0, mode, "npt_ber")
            compare(single, output)
        cells = [cell for cell, _ in xyz(multi[0] / "trajectory.xyz")]
        assert cells[0][0] > 30.0 > cells[-1][0], cells

    single = run(exe, root / "scr_single", frames, 1, 2, "npt_scr")
    multi = run(exe, root / "scr_batch", frames, 2, 2, "npt_scr")
    for a, b in zip(single, multi):
        compare(a, b)
    # Equal starting cells exercise common FFT plans. SCR must still produce distinct paths.
    twins = run(exe, root / "twins", [frames[0], frames[0]], 2, 2, "npt_scr")
    compare(twins[0], multi[0], tolerance=1e-6)
    assert xyz(twins[0] / "restart.xyz")[0][0] != xyz(twins[1] / "restart.xyz")[0][0]

    # Move the first lane to a different mesh and change its atom count. The second
    # lane now begins at a different position in every packed atom array.
    changed = run(exe, root / "different_first", [with_velocities(qnep_frames(small=True)[2]), frames[1]],
                  2, 2, "npt_scr")
    compare(multi[1], changed[1], tolerance=1e-6)
    # Alter only one velocity with fixed geometry and atom count.
    lines = frames[1].splitlines()
    row = lines[2].split()
    row[-1] = "0.1"
    lines[2] = " ".join(row)
    hot = run(exe, root / "hot_second", [frames[0], "\n".join(lines) + "\n"], 2, 2, "npt_scr")
    compare(multi[0], hot[0], tolerance=1e-6)
    assert xyz(multi[1] / "restart.xyz")[0][0] != xyz(hot[1] / "restart.xyz")[0][0]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {sys.argv[0]} /path/to/gpumd[-wpe]")
    with tempfile.TemporaryDirectory() as folder:
        check(Path(sys.argv[1]).resolve(), Path(folder))
    print("PASS: independent NPT cells, pressure, forces, stochastic streams and restart output")
