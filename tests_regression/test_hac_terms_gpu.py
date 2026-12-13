#!/usr/bin/env python3
"""Compare nve_batch HAC terms with independent atomic dumps. Pass gpumd[-wpe] and optionally --wpe."""

import argparse
import math
import platform
from pathlib import Path
import random
import shutil
import subprocess
import tempfile

from test_hnemd_single_gpu import MODEL, silicon


def currents(path):
    with path.open() as stream:
        for line in stream:
            count = int(line)
            next(stream)
            k, u, w = [[0.0] * 3 for _ in range(3)]
            for _ in range(count):
                # species, position, velocity in A/fs, potential, row-major virial
                a = list(map(float, next(stream).split()[4:]))
                v = [x * 10.18051 for x in a[:3]]
                kinetic = 0.5 * 28.0 * sum(x*x for x in v)
                for d in range(3):
                    k[d] += kinetic * v[d]
                    u[d] += a[3] * v[d]
                    w[d] += sum(a[4 + 3*d + j] * v[j] for j in range(3))
            yield k, u, w


def check(path, frames, window):
    lines = path.read_text().splitlines()
    rows = [list(map(float, s.split())) for s in lines if not s.startswith("#")]
    headers = {parts[0]: parts[1:] for line in lines if line.startswith("#")
               for parts in [line[1:].split()] if parts}
    assert len(frames) == 10
    if window == 1:
        assert headers["hac_terms_version"] == ["1"] and len(rows) == 7
    else:
        for key, value in {
            "hac_terms_version": ["2"], "n_lags": ["7"], "n_windows": ["2"],
            "window_intervals": ["4"], "last_window_intervals": ["2"],
            "integration": ["trapezoid_mean"], "time_axis": ["right_edge"],
        }.items():
            assert headers[key] == value, (path, key, headers.get(key))
        assert math.isclose(float(headers["sample_dt_ps"][0]), 0.0006)
        assert headers["columns"][0] == "time_ps" and len(headers["columns"]) == 19
        assert len(rows) == 2
    reference = []
    for lag in range(7):
        pairs = list(zip(frames, frames[lag:]))
        values = []
        for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
            for d in range(3):
                value = sum(a[i][d] * b[j][d] for a, b in pairs)
                if i != j:
                    value += sum(a[j][d] * b[i][d] for a, b in pairs)
                values.append(value / len(pairs))
        reference.append(values)
    for index, row in enumerate(rows):
        assert len(row) == 19
        if window == 1:
            right = index
            expected = reference[index]
        else:
            left = index * window
            right = min(left + window, 6)
            expected = [(reference[left][column] / 2 +
                         sum(reference[lag][column] for lag in range(left + 1, right)) +
                         reference[right][column] / 2) / (right - left)
                        for column in range(18)]
        assert math.isclose(row[0], right * 0.0006, abs_tol=1e-12)
        for column, value in enumerate(expected):
            assert math.isclose(row[column + 1], value, abs_tol=1e-5, rel_tol=1e-5), (
                path, index, column, row[column + 1], value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--wpe", action="store_true")
    args = parser.parse_args()
    exe = args.executable.resolve(strict=True)
    backend = "wpe" if args.wpe else "native"
    common = "potential nep.txt\ntime_step 0.2\nensemble nve\n"
    with tempfile.TemporaryDirectory(prefix="gpumd_hac_terms_") as tmp:
        root = Path(tmp)
        (root / "inputs").mkdir()
        shutil.copyfile(MODEL, root / "nep.txt")
        references = []
        # Three real lanes, one WPE padding slot and a one-lane tail.
        for lane in range(4):
            rng = random.Random(717 + lane)
            lines = silicon((4, 4, 4), 0).splitlines()
            lines[1] += ":mass:R:1:vel:R:3"
            for i in range(2, len(lines)):
                lines[i] += " 28 " + " ".join(str(rng.gauss(0, 0.002)) for _ in range(3))
            model = root / "model.xyz"
            model.write_text("\n".join(lines) + "\n")
            shutil.copyfile(model, root / "inputs" / f"{lane}.xyz")
            (root / "run.in").write_text(common + f"dump_xyz 3 dump{lane}.xyz velocity potential virial precision double\nrun 31\n")
            subprocess.run([exe], cwd=root, check=True, timeout=120)
            references.append(list(currents(root / f"dump{lane}.xyz")))
        for window in (1, 4):
            (root / "run.in").write_text(f"nve_batch 3 inputs 300 {backend}\n" + common +
                                         f"compute_hac 3 7 {window}\nhac_terms on\nrun 31\n")
            result = subprocess.run([exe], cwd=root, check=True, timeout=120, stdout=subprocess.PIPE, text=True)
            log = result.stdout
            assert log.count("NVE 31/31 steps (100%)") == 2, log
            assert "nve_batch 2/2 complete. HAC written for 4/4 trajectories." in log, log
            if platform.libc_ver()[0] == "glibc":
                assert log.count("Use the NEP4 potential with ") == 1, log
            diagnostics = (root / "batch_diagnostics.out").read_text()
            for lane in range(len(references)):
                mapping = f"inputs/{lane}.xyz -> hac_file_{lane}.out"
                assert mapping in diagnostics and mapping not in log
            assert len(list(root.glob("hac_terms_*.out"))) == len(references)
            for lane, frames in enumerate(references):
                check(root / f"hac_terms_file_{lane}.out", frames, window)
    print("HAC terms GPU regression passed")


if __name__ == "__main__":
    main()
