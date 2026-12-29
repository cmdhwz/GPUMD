#!/usr/bin/env python3
"""Compare long FFT HAC to direct GPU correlation and atomic dump sums."""
import argparse
import math
from pathlib import Path
import random
import shutil
import subprocess
import tempfile

from test_hnemd_single_gpu import MODEL, silicon

ND = 4096
NC = 4096


def invoke(executable, root, text):
    (root / "run.in").write_text(text)
    result = subprocess.run([str(executable)], cwd=root, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1200)
    assert result.returncode == 0, result.stdout
    return result.stdout


def read_currents(path):
    result = []
    with path.open() as stream:
        for line in stream:
            count = int(line)
            next(stream)
            current = [0.0] * 5
            for _ in range(count):
                values = list(map(float, next(stream).split()[4:]))
                x, y, z = (v * 10.18051 for v in values[:3])
                w = values[4:13]
                current[0] += w[0] * x + w[1] * y
                current[1] += w[2] * z
                current[2] += w[3] * x + w[4] * y
                current[3] += w[5] * z
                current[4] += w[6] * x + w[7] * y + w[8] * z
            result.append(current)
    return result


def rows(path):
    return [[float(x) for x in line.split()] for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--wpe", action="store_true")
    args = parser.parse_args()
    exe = args.executable.resolve(strict=True)
    backend = "wpe" if args.wpe else "native"
    with tempfile.TemporaryDirectory(prefix="gpumd_hac_fft_") as tmp:
        root = Path(tmp)
        shutil.copyfile(MODEL, root / "nep.txt")
        rng = random.Random(717)
        lines = silicon((4, 4, 4), 0).splitlines()
        lines[1] += ":mass:R:1:vel:R:3"
        for i in range(2, len(lines)):
            lines[i] += " 28 " + " ".join(str(rng.gauss(0, 0.002)) for _ in range(3))
        initial = "\n".join(lines) + "\n"
        (root / "model.xyz").write_text(initial)
        (root / "inputs").mkdir()
        for name in ("a", "b"):
            (root / "inputs" / f"{name}.xyz").write_text(initial)
        common = f"potential nep.txt\ntime_step 0.2\nensemble nve\ncompute_hac 1 {NC} 1\n"
        log = invoke(exe, root, f"nve_batch 2 inputs 300 {backend}\n" + common + f"run {ND}\n")
        assert "HAC FFT: length 8192, samples 4096, lags 4096, lanes 2." in log, log
        fft = {name: rows(root / f"hac_file_{name}.out") for name in ("a", "b")}
        log = invoke(exe, root, f"nve_batch 2 inputs 300 {backend}\n" + common + f"hac_terms on\nrun {ND}\n")
        assert "HAC FFT:" not in log
        for name in ("a", "b"):
            direct = rows(root / f"hac_file_{name}.out")
            assert len(direct) == len(fft[name]) == NC
            if args.wpe:
                # Independent WPE MD runs have small trajectory rounding differences.
                for i in range(1, 6):
                    peak = max(abs(row[i]) for row in fft[name] + direct)
                    error = max(abs(fft[name][lag][i] - direct[lag][i]) for lag in range(NC))
                    assert error <= 3e-5 * peak, (name, i, error, peak)
            else:
                for lag in range(NC):
                    for i in range(1, 6):
                        assert math.isclose(fft[name][lag][i], direct[lag][i], rel_tol=2e-7, abs_tol=1e-8), (name, lag, i)
        log = invoke(exe, root, common + f"dump_xyz 1 atomic.xyz velocity potential virial precision double\nrun {ND}\n")
        assert "HAC FFT: length 8192, samples 4096, lags 4096, lanes 1." in log, log
        ordinary = rows(root / "hac.out")
        assert len(ordinary) == NC
        currents = read_currents(root / "atomic.xyz")
        assert len(currents) == ND
        for lag in (0, 1, 31, 1023, NC - 1):
            expected = [0.0] * 5
            for t in range(ND - lag):
                a, b = currents[t], currents[t + lag]
                for i in range(5):
                    expected[i] += a[i] * (b[i] + (b[i ^ 1] if i < 4 else 0.0))
            for i in range(5):
                expected[i] /= ND - lag
                assert math.isclose(ordinary[lag][i + 1], expected[i], rel_tol=3e-4, abs_tol=1e-5), (lag, i, expected[i], ordinary[lag][i + 1])
    print("HAC FFT regression passed")


if __name__ == "__main__":
    main()
