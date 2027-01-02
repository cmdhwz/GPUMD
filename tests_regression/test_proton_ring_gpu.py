#!/usr/bin/env python3
"""Compare proton-ring observations across batch widths on a fixed O-H-O fixture."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import netCDF4
import numpy as np

from test_qnep_hnemd_gpu import compact_model
from test_qnep_md_batch_gpu import execute
from test_nvt_batch_gpu import compare_xyz


def run(executable, root, model, width, wpe, enabled=True, chloride=False):
    root.mkdir()
    shutil.copyfile(model, root / "nep.txt")
    for case in ("case_0", "case_1"):
        directory = root / case
        directory.mkdir()
        (directory / "model.xyz").write_text(
            '3\nLattice="13.5 0 0 0 13.5 0 0 0 13.5" pbc="T T T" '
            'Properties=species:S:1:pos:R:3:vel:R:3\n'
            'O 4.0 4.0 4.0 0 0 0\n'
            'H 5.0 4.0 4.0 0 0 0\n'
            + ('Cl' if chloride else 'O') + ' 6.4 4.0 4.0 0 0 0\n', encoding="utf-8")
        (directory / "pairs.dat").write_text(
            'proton_pairs_v1\ngeom OHO 2.2 2.65 0.8 120 0.02\n'
            'geom OHCl 2.2 2.65 0.8 120 0.02\n'
            + ('contact OHCl 2.0 2.3 120\n' if chloride else '') + '1 0 2\n',
            encoding="utf-8")
    lines = [
        f'pimd_batch {width} .{" wpe" if wpe else ""}', 'potential nep.txt',
        'kspace pppm 0.5', 'seed 113', 'time_step 0.1',
        'ensemble pimd 2 300 300 100']
    if enabled:
        lines.append('compute_proton_ring 1 pairs pairs.dat')
    lines += ['run 4', 'ensemble rpmd 2', 'dump_beads 4 1 1']
    if enabled:
        lines.append('compute_proton_ring 1 pairs pairs.dat')
    lines += ['run 4']
    execute(executable, root, lines)


def checkpoint_case(executable, root, model, wpe):
    root.mkdir()
    shutil.copyfile(model, root / "nep.txt")
    case = root / "case_0"
    case.mkdir()
    (case / "model.xyz").write_text(
        '3\nLattice="13.5 0 0 0 13.5 0 0 0 13.5" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:vel:R:3\n'
        'O 4.0 4.0 4.0 0 0 0\nH 5.0 4.0 4.0 0 0 0\n'
        'O 6.4 4.0 4.0 0 0 0\n', encoding="utf-8")
    (case / "pairs.dat").write_text(
        'proton_pairs_v1\ngeom OHO 2.2 2.65 0.8 120 0.02\n1 0 2\n', encoding="utf-8")
    lines = [f'pimd_batch 1 .{" wpe" if wpe else ""}', 'potential nep.txt',
             'kspace pppm 0.5', 'seed 113', 'time_step 0.1',
             'ensemble pimd 2 300 300 100', 'compute_proton_ring 1 pairs pairs.dat',
             'dump_pimd_restart 1000 backups', 'run 2000']
    (root / "run.in").write_text("\n".join(lines) + "\n", encoding="utf-8")
    continuation = root.parent / (root.name + "_continuation")
    continuation.mkdir()
    shutil.copyfile(model, continuation / "nep.txt")
    dest = continuation / "case_0"
    dest.mkdir()
    for name in ("model.xyz", "pairs.dat"):
        shutil.copyfile(case / name, dest / name)
    backup = case / "backups/restart_beads_step_0000001000.xyz"
    with open(root / "run.log", "w", encoding="utf-8") as log:
        proc = subprocess.Popen([str(executable)], cwd=root, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while not backup.is_file():
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("No middle checkpoint: " + (root / "run.log").read_text())
                time.sleep(.005)
            shutil.copyfile(backup, dest / "restart_beads.xyz")
            shutil.copyfile(case / "proton_s0001.nc.state.1000",
                            dest / "proton_s0001.nc.state.1000")
            shutil.copyfile(case / "proton_s0001.nc", dest / "proton_s0001.nc")
            assert proc.wait(timeout=180) == 0, (root / "run.log").read_text()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    execute(executable, continuation,
            lines[:1] + ['read_pimd_restart restart_beads.xyz continue'] + lines[1:])
    with netCDF4.Dataset(case / "proton_s0001.nc") as expected, \
            netCDF4.Dataset(dest / "proton_s0001.nc") as actual:
        for name in ("centroid_hist", "bead_hist", "stats", "events", "clip_seen",
                     "block_range", "block_valid_steps", "block_joint_centroid", "block_joint_bead"):
            np.testing.assert_array_equal(actual[name][:], expected[name][:])
        for name in ("clip_event", "clip_step", "clip_delta", "clip_frame"):
            assert (name in actual.variables) == (name in expected.variables)
            if name in actual.variables:
                np.testing.assert_array_equal(actual[name][:], expected[name][:])


def read(path):
    with netCDF4.Dataset(path) as dataset:
        assert dataset["block_joint_centroid"][:].sum() == dataset["centroid_hist"][:].sum()
        assert dataset["block_joint_bead"][:].sum() == dataset["bead_hist"][:].sum()
        assert dataset["block_valid_steps"][:].sum() == dataset["stats"][:, 4].sum()
        assert dataset["block_range"][:].tolist() == [[1, 4]]
        assert dataset["block_valid_steps"][:].sum() == 3
        assert dataset["clip_seen"][:].sum() == 0
        return {name: np.asarray(dataset.variables[name][:])
                for name in ("centroid_hist", "bead_hist")}


def single_case(executable, root, model, reference):
    root.mkdir()
    shutil.copyfile(model, root / "nep.txt")
    shutil.copyfile(reference / "model.xyz", root / "model.xyz")
    shutil.copyfile(reference / "pairs.dat", root / "pairs.dat")
    execute(executable, root, [
        'potential nep.txt', 'kspace pppm 0.5', 'time_step 0.1',
        'ensemble pimd 2 300 300 100', 'compute_proton_ring 1 pairs pairs.dat',
        'run 4'])
    hist = read(root / "proton_s0001.nc")
    assert hist["centroid_hist"].sum() == 4
    assert hist["bead_hist"].sum() == 8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("executable", type=lambda p: Path(p).resolve())
    parser.add_argument("--wpe", action="store_true")
    parser.add_argument("--salt-model", type=lambda p: Path(p).resolve())
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="proton_ring_") as tmp:
        root = Path(tmp)
        model = root / "model.txt"
        compact_model(model)
        run(args.executable, root / "one", model, 1, args.wpe)
        run(args.executable, root / "two", model, 2, args.wpe)
        run(args.executable, root / "off", model, 2, args.wpe, enabled=False)
        single_case(args.executable, root / "single", model, root / "one" / "case_0")
        for case in ("case_0", "case_1"):
            for stage in (1, 2):
                first = read(root / "one" / case / f"proton_s{stage:04d}.nc")
                second = read(root / "two" / case / f"proton_s{stage:04d}.nc")
                for name in first:
                    np.testing.assert_array_equal(first[name], second[name])
                assert first["centroid_hist"].sum() == 4
                assert first["bead_hist"].sum() == 8
            for bead in range(2):
                compare_xyz(root / "two" / case / f"beads_dump_{bead}.xyz",
                            root / "off" / case / f"beads_dump_{bead}.xyz", 1,
                            rel_tol=2e-3, abs_tol=2e-4, expected_columns=(10,))
        if args.salt_model:
            run(args.executable, root / "salt", args.salt_model, 2, args.wpe, chloride=True)
            for case in ("case_0", "case_1"):
                with netCDF4.Dataset(root / "salt" / case / "proton_s0001.nc") as dataset:
                    assert dataset["pairs"][0, 3] == 1
                    assert dataset["centroid_hist"][:].sum() == 4
                    assert dataset["block_valid_steps"][:, 1].sum() == 3
                with netCDF4.Dataset(root / "salt" / case / "proton_s0002.nc") as dataset:
                    assert (dataset["events"][:, 5] == 9).sum() == 1
        if args.restart:
            checkpoint_case(args.executable, root / "restart", model, args.wpe)
    print("proton-ring batch width regression passed")


if __name__ == "__main__":
    main()
