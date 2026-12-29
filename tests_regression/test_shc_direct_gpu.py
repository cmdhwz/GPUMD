"""Check ordinary SHC against dumped velocities and virials across ring wrap and a partial tile."""
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from test_hnemd_single_gpu import MODEL, silicon


def check(exe, work):
    (work / "model.xyz").write_text(silicon((4, 4, 4), 0))
    (work / "run.in").write_text(
        f"potential {MODEL}\nvelocity 300 seed 42\ntime_step 0.2\nensemble nve\n"
        "dump_xyz 4 frames.xyz velocity virial precision double\n"
        "compute_shc 4 100 0 8 750\nrun 441\n")
    subprocess.run([exe], cwd=work, check=True, timeout=120)
    frames = []
    with (work / "frames.xyz").open() as stream:
        for line in stream:
            count = int(line)
            next(stream)
            frames.append([list(map(float, next(stream).split()[4:10])) for _ in range(count)])
    assert len(frames) == 110
    rows = [list(map(float, line.split())) for line in (work / "shc.out").read_text().splitlines()
            if not line.startswith("#")]
    assert len(rows) == 199 + 8
    ref = []
    for lag in range(-99, 100):
        # Dump velocities are in A/fs. SHC uses A/ps and the same 11 origins for every lag.
        sums = [0.0, 0.0]
        for t in range(99, 110):
            for v, s in zip(frames[t + min(lag, 0)], frames[t - max(lag, 0)]):
                sums[0] += v[0] * s[3] + v[1] * s[4]
                sums[1] += v[2] * s[5]
        scale = 1000 / 11 * (1 + math.cos(math.pi * lag / 100)) / 2
        ref.append([lag * 0.0008, scale * sums[0], scale * sums[1]])
    for i in range(1, 9):
        omega = i * 750 / 8
        ref.append([omega] + [0.0016 * sum(r[k] * math.cos(omega * r[0]) for r in ref[:199])
                              for k in (1, 2)])
    for got, expected in zip(rows, ref):
        assert len(got) == 3
        for x, y in zip(got, expected):
            assert math.isclose(x, y, rel_tol=6e-6, abs_tol=1e-8), (got, expected)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        check(Path(sys.argv[1]).resolve(), Path(folder))
    print("Direct SHC GPU regression passed")
