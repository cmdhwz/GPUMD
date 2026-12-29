#!/usr/bin/env python3
"""Compare native NEP batch specializations with equivalent generic models on GPU."""
from pathlib import Path
import subprocess
import sys
import tempfile

from test_hnemd_single_gpu import MODEL, silicon
from test_nvt_batch_gpu import compare_xyz


def model(channels, generic):
    # Truncate the Si fixture for the 7-channel case. A trailing zero basis
    # coefficient forces generic dispatch without changing the potential.
    lines = MODEL.read_text().splitlines()
    assert len(lines) == 3715 and lines[2].strip() == "n_max 10 10"
    basis = 9 if channels == 7 else 11
    lines[2] = f"n_max {channels - 1} {channels - 1}"
    degree = basis - 1 + generic
    lines[3] = f"basis_size {degree} {degree}"
    values = lines[6:]
    result = lines[:6]
    for start in range(0, 3300, 11):
        result.extend(values[start:start + channels])
    result.extend(values[3300:3401])
    for start in (3401, 3522):
        for n in range(channels):
            i = start + 11 * n
            result.extend(values[i:i + basis])
            if generic:
                result.append("0")
    for i in range(3643, 3709, 11):
        result.extend(values[i:i + channels])
    return "\n".join(result) + "\n"


def run(exe, path, channels, generic):
    path.mkdir()
    (path / "nep.txt").write_text(model(channels, generic))
    for i in range(2):
        case = path / "cases" / str(i)
        case.mkdir(parents=True)
        # Vacancies give a partially filled last warp.
        lines = silicon((5, 5, 5), 0.02 * i).splitlines()
        lines[0] = "999"
        (case / "model.xyz").write_text("\n".join(lines[:-1]) + "\n")
    (path / "run.in").write_text(
        "nvt_batch 2 cases native\npotential nep.txt\nvelocity 300 seed 91\n"
        "time_step 0.1\nensemble nvt_lan 300 300 100\n"
        "dump_xyz 1 state.xyz mass velocity force potential virial precision double\nrun 2\n")
    result = subprocess.run([str(exe)], cwd=path, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, timeout=120)
    assert result.returncode == 0, result.stdout


if __name__ == "__main__":
    executable = Path(sys.argv[1]).resolve(strict=True)
    for count in (7, 11):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run(executable, root / "ref", count, True)
            run(executable, root / "fast", count, False)
            for lane in ("0", "1"):
                name = Path("cases") / lane / "state.xyz"
                compare_xyz(root / "ref" / name, root / "fast" / name, 2, abs_tol=5e-5)

            # A single 999-atom cell exercises the last half-warp of the radial kernel.
            for name in ("ref", "fast"):
                case = root / name / "cases" / "0"
                (case / "run.in").write_text(
                    "potential ../../nep.txt\nvelocity 300 seed 91\ntime_step 0.1\nensemble nve\n"
                    "dump_xyz 1 single.xyz mass velocity force potential virial precision double\nrun 2\n")
                subprocess.run([str(executable)], cwd=case, check=True, timeout=120)
            name = Path("cases/0/single.xyz")
            compare_xyz(root / "ref" / name, root / "fast" / name, 2, abs_tol=5e-5)
    print("Native NEP 7/11 batch and single regression passed")
