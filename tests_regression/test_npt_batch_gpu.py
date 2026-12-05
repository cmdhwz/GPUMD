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


def run(exe, work, frames, width, mode, method):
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
                     "dump_thermo 1\ndump_xyz 2 trajectory.xyz mass velocity force potential virial precision double\n"
                     f"dump_restart 4 backup_{stage}\nrun 4\n")
    (work / "run.in").write_text("".join(lines))
    proc = subprocess.run([str(exe)], cwd=work, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=180)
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


def check(exe, root):
    frames = [with_velocities(qnep_frames()[i]) for i in (0, 2)]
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
