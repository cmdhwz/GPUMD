"""Per-lane NVE thermo regression. Pass gpumd or gpumd-wpe --wpe."""
import argparse
import math
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

from test_hnemd_single_gpu import MODEL as SI_MODEL, silicon
from test_nvt_batch_gpu import compare_thermo
from test_qnep_hnemd_gpu import MODEL, water


def check(exe, root, backend, kind, mixed=False):
    inputs = root / "inputs"
    inputs.mkdir()
    kspace = ""
    if kind == "charge":
        shutil.copyfile(MODEL, root / "nep.txt")
        kspace = "kspace pppm 0.5\n"
    else:
        model = SI_MODEL.read_text().splitlines()
        if kind == "zbl":
            model[0] = model[0].replace("nep4", "nep4_zbl", 1)
            model.insert(1, "zbl 1.25 2.5 0.7")
        (root / "nep.txt").write_text("\n".join(model) + "\n")
    outputs = []
    for i, stem in enumerate(("restart_step_0000000001", "b", "c", "z")):
        if kind == "charge":
            lines = water().splitlines()
        else:
            lines = silicon((4, 4, 5) if mixed and stem == "c" else (4, 4, 4), 0).splitlines()
            lines[1] += ":mass:R:1:vel:R:3"
            rng = random.Random(41)
            for j in range(2, len(lines)):
                lines[j] += " 28 " + " ".join(str(rng.gauss(0, 0.001)) for _ in range(3))
        for j in range(2, len(lines)):
            fields = lines[j].split()
            lines[j] = " ".join(fields[:-3] + [str(float(v) * (i + 1)) for v in fields[-3:]])
        (inputs / (stem + ".xyz")).write_text("\n".join(lines) + "\n")
        suffix = stem[8:] if i == 0 else "file_" + stem
        outputs.append(root / ("thermo_" + suffix + ".out"))

    def run(width, commands, valid=True):
        (root / "run.in").write_text(
            f"nve_batch {width} inputs 300 {backend}\npotential nep.txt\n{kspace}"
            f"time_step 0.1\nensemble nve\n{commands}\nrun 31\n")
        result = subprocess.run([exe], cwd=root, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, timeout=120)
        assert (result.returncode == 0) == valid, result.stdout
        if valid:
            assert "nve_batch force backend: " + backend in result.stdout, result.stdout
        else:
            assert "dump_thermo" in result.stdout
        return result.stdout

    run(1, "dump_thermo 4\ncompute_hac 3 7 1" if mixed else "dump_thermo 4")
    for path in outputs:
        shutil.copyfile(path, path.with_suffix(".ref"))
        if mixed:
            hac = root / path.name.replace("thermo_", "hac_")
            shutil.copyfile(hac, hac.with_suffix(".ref"))
    log = run(3, "dump_thermo 4\ncompute_hac 3 7 1")
    if mixed:
        assert "nve_batch: 4 trajectories, 2 batches" in log, log
    assert not (root / "thermo.out").exists()
    temperatures = []
    for path in outputs:
        assert (root / path.name.replace("thermo_", "hac_")).exists()
        rows = [r.split() for r in path.read_text().splitlines() if r and not r.startswith("#")]
        assert len(rows) == 7 and all(len(row) == 18 for row in rows)
        temperatures.append(float(rows[0][0]))
        compare_thermo(path.with_suffix(".ref"), path, steps=7, rel_tol=5e-4, abs_tol=1e-4)
        if mixed:
            hac = root / path.name.replace("thermo_", "hac_")
            def read_hac(file):
                return [[float(x) for x in line.split()] for line in file.read_text().splitlines()
                        if line.strip() and not line.lstrip().startswith("#")]
            left, right = read_hac(hac.with_suffix(".ref")), read_hac(hac)
            assert left and len(left) == len(right)
            for a, b in zip(left, right):
                assert len(a) == len(b)
                for x, y in zip(a, b):
                    assert math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, rel_tol=5e-4, abs_tol=1e-4)
    assert len(set(temperatures)) == 4
    run(2, "dump_thermo 0", False)
    run(2, "dump_thermo 1\ndump_thermo 2", False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--wpe", action="store_true")
    args = parser.parse_args()
    for kind in ("charge", "nep", "zbl"):
        with tempfile.TemporaryDirectory() as tmp:
            check(args.executable.resolve(strict=True), Path(tmp), "wpe" if args.wpe else "native", kind)
    if not args.wpe:
        with tempfile.TemporaryDirectory() as tmp:
            check(args.executable.resolve(strict=True), Path(tmp), "native", "nep", mixed=True)
    print("Per-trajectory NVE thermo regression passed")
