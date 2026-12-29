#!/usr/bin/env python3
"""Compare directory replicas with separate HNEMD restart runs on a GPU."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

from test_qnep_hnemd_gpu import MODEL, water, rows


def invoke(exe, work, command, success=True):
    work.mkdir()
    shutil.copyfile(MODEL, work / "nep.txt")
    (work / "run.in").write_text(
        f"{command}\npotential nep.txt\nkspace pppm 0.5\ntime_step 0.1\n"
        "ensemble nvt_nhc 300 300 100\ncompute_hnemd 2 0.0001 0 0\nrun 20\n")
    result = subprocess.run([str(exe)], cwd=work, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=600)
    assert (result.returncode == 0) == success, result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--wpe", action="store_true")
    args = parser.parse_args()
    exe = args.executable.resolve(strict=True)
    backend = "wpe" if args.wpe else "native"
    with tempfile.TemporaryDirectory(prefix="hnemd_replicas_") as tmp:
        root = Path(tmp)
        restarts = root / "restarts"
        restarts.mkdir()
        first = water()
        second = first.replace('13.5 0 0 0 13.5 0 0 0 13.5',
                               '14.0 0 0 0 14.0 0 0 0 14.0')
        for name, content in (("a", first), ("b", second), ("c", first)):
            (restarts / f"{name}.xyz").write_text(content)
        invoke(exe, root / "batch", f"hnemd_batch 2 {restarts} replicas {backend}")
        for name in "abc":
            single = root / f"single_{name}"
            invoke(exe, single, f"hnemd_batch {restarts / (name + '.xyz')} {backend}")
            for axis in "xyz":
                actual = rows(restarts / name / f"kappa_{axis}.out")
                expected = rows(single / f"kappa_{axis}.out")
                for arow, erow in zip(actual, expected):
                    for a, e in zip(arow, erow):
                        assert abs(a - e) <= 1e-5 * max(1.0, abs(e)), (name, axis, a, e)
        bad = root / "bad"
        bad.mkdir()
        no_vel = first.splitlines()
        no_vel[1] = no_vel[1].replace(":vel:R:3", "")
        no_vel[2:] = [" ".join(line.split()[:4]) for line in no_vel[2:]]
        (bad / "missing_velocity.xyz").write_text("\n".join(no_vel) + "\n")
        invoke(exe, root / "negative", f"hnemd_batch 2 {bad} replicas {backend}", False)
        invoke(exe, root / "invalid_count", f"hnemd_batch 0 {restarts} replicas {backend}", False)
    print("HNEMD restart replicas passed")


if __name__ == "__main__":
    main()
