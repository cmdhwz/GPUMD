#!/usr/bin/env python3
"""GPU regression: python3 test_qnep_wpe_queue_gpu.py /path/to/gpumd-wpe."""
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from test_qnep_hnemd_gpu import compact_model, water


def run(exe, work, model, queue, hnemd, count):
    work.mkdir()
    shutil.copyfile(model, work / "nep.txt")
    if hnemd:
        (work / "model.xyz").write_text(water(), encoding="utf-8")
        lines = ["potential nep.txt", "kspace pppm 0.5", "time_step 0.1",
                 "ensemble nvt_nhc 300 300 100", "run 4", "hnemd_batch current wpe",
                 "ensemble nvt_nhc 300 300 100", "compute_hnemd 2 0.0001 0 0",
                 "wpe_batch_check_interval 1", "run 4"]
    else:
        (work / "inputs").mkdir()
        for i in range(count):
            (work / "inputs" / f"{i}.xyz").write_text(water(), encoding="utf-8")
        lines = [f"nve_batch {count} inputs 300 wpe", "potential nep.txt", "kspace pppm 0.5",
                 "time_step 0.1", "ensemble nve", "compute_hac 1 2 1", "run 4"]
    (work / "run.in").write_text("\n".join(lines) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env["GPUMD_WPE_QNEP_QUEUE"] = "1" if queue else "0"
    env["GPUMD_WPE_BATCH_CHECK_INTERVAL"] = "1"
    result = subprocess.run([str(exe)], cwd=work, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    assert result.returncode == 0, result.stdout
    assert ("separate WPE instances" in result.stdout) != queue, result.stdout
    if hnemd:
        assert f"using {4 if queue else 3} WPE force lanes (3 driven trajectories)" in result.stdout
        files = [f"kappa_{axis}.out" for axis in "xyz"]
    else:
        if queue:
            assert f"requesting {count + count % 2} WPE PIMD force lanes" in result.stdout
        files = [f"hac_file_{i}.out" for i in range(count)]
    diagnostics = result.stdout
    if (work / "batch_diagnostics.out").exists():
        diagnostics += (work / "batch_diagnostics.out").read_text(encoding="utf-8")
    assert "initial WPE force, potential and atomic virial checked" in diagnostics, diagnostics
    return [work / name for name in files]


def compare(a, b, hnemd):
    def rows(path):
        result = [[float(x) for x in line.split()] for line in path.read_text().splitlines()
                  if line.strip() and not line.lstrip().startswith("#")]
        assert result and all(math.isfinite(x) for row in result for x in row), path
        return result
    left, right = rows(a), rows(b)
    assert len(left) == len(right), (a, b)
    scales = [max(1e-8, *(abs(row[col]) for row in left),
                  *(abs(row[col]) for row in right)) for col in range(len(left[0]))] if hnemd else []
    for x, y in zip(left, right):
        assert len(x) == len(y)
        for col, (u, v) in enumerate(zip(x, y)):
            if hnemd:
                assert abs(u - v) <= 5e-4 * scales[col] + 1e-8, (a, b, col, u, v)
            else:
                assert math.isclose(u, v, rel_tol=2e-3, abs_tol=1e-7), (a, b, u, v)


def run_directory(exe, work, model, queue):
    work.mkdir()
    shutil.copyfile(model, work / 'nep.txt')
    for i in range(3):
        case = work / f'case_{i}'
        case.mkdir()
        (case / 'model.xyz').write_text(water(), encoding='utf-8')
    lines = ['hnemd_batch 3 . single wpe', 'potential nep.txt', 'kspace pppm 0.5',
             'velocity 300 seed 1234', 'time_step 0.1', 'ensemble nvt_lan 300 300 100',
             'dump_thermo 2', 'run 4', 'ensemble nvt_nhc 300 300 100',
             'compute_hnemd 2 0.0001 0 0', 'wpe_batch_check_interval 1', 'run 4']
    (work / 'run.in').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    env = os.environ.copy()
    env['GPUMD_WPE_QNEP_QUEUE'] = '1' if queue else '0'
    env['GPUMD_WPE_BATCH_CHECK_INTERVAL'] = '1'
    result = subprocess.run([str(exe)], cwd=work, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    assert result.returncode == 0, result.stdout
    if queue:
        assert '3 independent NVT trajectories requesting 4 WPE PIMD force lanes' in result.stdout
        assert 'using a shared WPE PIMD force queue' in result.stdout
    else:
        assert 'nvt_batch: 3 independent trajectories using separate WPE instances' in result.stdout
    return [work / f'case_{i}' / 'kappa_x.out' for i in range(3)]


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    exe = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="gpumd_qnep_wpe_queue_") as tmp:
        root = Path(tmp)
        model = root / "model.txt"
        compact_model(model)
        original = model.read_text(encoding="utf-8")
        for mode in (1, 2):
            model.write_text(original.replace("nep4_charge1", f"nep4_charge{mode}", 1), encoding="utf-8")
            for hnemd, count in ((False, 2), (False, 3), (True, 3)):
                name = f"{mode}_{hnemd}_{count}"
                separate = run(exe, root / (name + "_separate"), model, False, hnemd, count)
                queue = run(exe, root / (name + "_queue"), model, True, hnemd, count)
                for a, b in zip(separate, queue):
                    compare(a, b, hnemd)
            separate = run_directory(exe, root / f'{mode}_directory_separate', model, False)
            queue = run_directory(exe, root / f'{mode}_directory_queue', model, True)
            for a, b in zip(separate, queue):
                compare(a, b, True)
    print("qNEP WPE queue GPU regression passed")


if __name__ == "__main__":
    main()
