"""Run independent GPUMD batch cases on a selected list of visible GPUs."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


def devices(request, visible):
    indices = [int(i) for i in request.split(",")]
    if min(indices) < 0 or len(set(indices)) != len(indices):
        raise ValueError("GPU indices must be distinct and nonnegative")
    if visible is None:
        return [str(i) for i in indices]
    allowed = [s.strip() for s in visible.split(",")]
    if max(indices) >= len(allowed) or not all(allowed) or "-1" in allowed:
        raise ValueError("GPU index outside CUDA_VISIBLE_DEVICES")
    result = [allowed[i] for i in indices]
    if len(set(result)) != len(result):
        raise ValueError("Repeated CUDA device")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--devices", required=True, help="visible GPU indices, e.g. 0,1")
    parser.add_argument("--logs", type=Path, default=Path("batch-logs"))
    args = parser.parse_args()
    try:
        selected = devices(args.devices, os.environ.get("CUDA_VISIBLE_DEVICES"))
    except ValueError as error:
        parser.error(str(error))
    binary = str(Path(shutil.which(args.binary) or args.binary).resolve(strict=True))
    # Older executables ignore arguments and immediately read run.in.
    with tempfile.TemporaryDirectory() as empty:
        probe = subprocess.run([binary, "--batch-shard-info"], cwd=empty, capture_output=True, text=True)
        if probe.returncode or probe.stdout.strip() != "gpumd-batch-shard-v1":
            parser.error("This executable does not support --batch-shard")
    args.logs.mkdir()
    workers = []
    try:
        for rank, device in enumerate(selected):
            with (args.logs / f"worker-{rank}.log").open("xb") as log:
                workers.append(subprocess.Popen(
                    [binary, "--batch-shard", str(rank), str(len(selected))],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                    stdout=log, stderr=subprocess.STDOUT))
        codes = [None] * len(workers)
        while any(code is None for code in codes):
            for idx, worker in enumerate(workers):
                if codes[idx] is None:
                    code = worker.poll()
                    if code is not None:
                        codes[idx] = code
                        if code != 0:
                            for other in workers:
                                if other.poll() is None:
                                    other.terminate()
                            parser.error(f"Worker {idx} exited with code {code}, see {args.logs}")
            if any(code is None for code in codes):
                time.sleep(0.2)
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()


if __name__ == "__main__":
    main()
