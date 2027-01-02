"""Run with python tests_regression/test_gpu_shard_launcher.py. Requires no GPU."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from gpumd_multi_gpu import devices


def test_devices():
    assert devices("2,0", None) == ["2", "0"]
    assert devices("1,0", "GPU-a,GPU-b") == ["GPU-b", "GPU-a"]
    for request, visible in [("0,0", None), ("-1", None), ("2", "3,5"), ("0", ""),
                             ("0,1", "3,3"), ("0", "-1")]:
        try:
            devices(request, visible)
        except ValueError:
            continue
        raise AssertionError((request, visible))


if __name__ == "__main__":
    test_devices()
