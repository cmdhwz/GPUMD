#!/usr/bin/env python3
"""GPU regression: python test_proton_hopping_gpu.py /path/to/gpumd."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

MODEL = Path(__file__).resolve().parent.parent / "tests_pytest/fixtures/models/nep_water.txt"
FRAME = '''3
Lattice="20 0 0 0 20 0 0 0 20" pbc="T T T" Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3
O 4 5 5 100000000 0 0 0
O 6 5 5 100000000 0 0 0
H 4.8 5 5 100000000 1 0 0
'''


def run(executable, directory, dwell):
    directory.mkdir()
    case = directory / "cases" / "case1"
    case.mkdir(parents=True)
    (case / "model.xyz").write_text(FRAME)
    shutil.copyfile(MODEL, directory / "nep.txt")
    (directory / "run.in").write_text(
        "nvt_batch 1 cases\npotential nep.txt\ntime_step 0.01\n"
        "ensemble nvt_lan 300 300 1000000000000\n"
        f"compute_proton_hopping 1 1.30 0.10 {dwell}\nrun 180\n")
    result = subprocess.run([str(executable)], cwd=directory, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    assert result.returncode == 0, result.stdout
    events = [line.split() for line in (case / "proton_events.out").read_text().splitlines()
              if not line.startswith("#")]
    rows = [line.split() for line in (case / "proton_hopping.out").read_text().splitlines()
            if not line.startswith("#")]
    assert rows and int(rows[-1][1]) == len(events), rows
    return events


def main():
    exe = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="proton_hopping_") as tmp:
        root = Path(tmp)
        events = run(exe, root / "crossing", 0.1)
        assert len(events) == 1 and events[0][2:] == ["3", "1", "2"], events
        assert float(events[0][1]) > float(events[0][0]), events
        assert not run(exe, root / "transient", 5), "short residence must not confirm"
    print("proton hopping GPU regression passed")


if __name__ == "__main__":
    main()
