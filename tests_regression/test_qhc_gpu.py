#!/usr/bin/env python3
"""Run: python -B test_qhc_gpu.py /absolute/path/to/gpumd [--wpe]."""
import argparse
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import numpy as np

from test_pimd_slots_npt_gpu import source_ring
from test_nvt_batch_gpu import xyz
from test_qnep_hnemd_gpu import MODEL, water


COMMON = ["potential nep.txt", "kspace pppm 0.5", "time_step 0.1"]
QHC = "compute_qhc 1 20 1 1 save_stream"


def prepare(root, structure=True):
    root.mkdir()
    shutil.copyfile(MODEL, root / "nep.txt")
    if structure:
        (root / "model.xyz").write_text(water())


def run(exe, root, lines, width=4, succeeds=True):
    (root / "run.in").write_text("\n".join(lines) + "\n")
    env = dict(os.environ, GPUMD_QHC_REPLAY_BATCH=str(width))
    result = subprocess.run([str(exe)], cwd=root, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    (root / "run.log").write_text(result.stdout, encoding="utf-8")
    assert (result.returncode == 0) == succeeds, (root, result.stdout)
    return result.stdout


def result(root, stem=""):
    output = root / ("qhc" + stem + ".out")
    header = {line.split()[1]: " ".join(line.split()[2:])
              for line in output.read_text().splitlines() if line.startswith("#")}
    raw = (root / ("qhc_stream" + stem + ".bin")).read_bytes()
    magic, version, count, species, _, _, temperature, _ = struct.unpack("<4s4i3d", raw[:44])
    assert magic == b"QHC1" and version == 1 and count > 0
    values = np.frombuffer(raw[44:], dtype="<f8").reshape(count, 3 + 3 * species)
    assert np.isfinite(values).all() and np.isfinite(np.loadtxt(output)).all()
    return header, temperature, values


def relative(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)


def check_numpy(path, header, temperature, values):
    count = len(values)
    species = (values.shape[1] - 3) // 3
    tau = int(header["projection_block_frames"])
    blocks = (count - 1) // tau
    n = values[:, 3:].reshape(count, species, 3)
    integrated = (values[:-1] + values[1:]) * 0.5
    integrated = integrated[:blocks * tau].reshape(blocks, tau, -1).sum(axis=1)
    j_block = integrated[:, :3]
    n_block = integrated[:, 3:].reshape(blocks, species, 3).transpose(0, 2, 1)
    j_block -= j_block.mean(axis=0)
    n_block -= n_block.mean(axis=0)
    j_block = j_block.reshape(-1)
    n_block = n_block.reshape(-1, species)
    eig, vec = np.linalg.eigh(n_block.T @ n_block)
    keep = eig > 1e-8 * max(eig.max(), 0)
    beta = vec[:, keep] @ ((vec[:, keep].T @ (n_block.T @ j_block)) / eig[keep])
    assert relative(beta, np.fromstring(header["beta_species"], sep=" ")) < 2e-4
    projected = values[:, :3] - np.einsum("tsd,s->td", n, beta)
    projected -= projected.mean(axis=0)
    output = np.loadtxt(path / "qhc.out")
    hac = np.array([np.mean(projected[:count - lag] * projected[lag:], axis=0)
                    for lag in range(len(output))])
    assert relative(hac, output[:, 1:4]) < 2e-4
    dt_fs = float(header["dt_sample_fs"])
    factor = (dt_fs / 10.18051) * 0.5 * 1.573769e5 / (8.617343e-5 * temperature**2 * float(header["volume_A3"]))
    rtc = np.vstack((np.zeros(3), np.cumsum(factor * (hac[:-1] + hac[1:]), axis=0)))
    assert relative(rtc, output[:, 4:7]) < 2e-4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--wpe", action="store_true")
    args = parser.parse_args()
    exe = args.executable.resolve(strict=True)
    backend = "wpe" if args.wpe else "native"
    with tempfile.TemporaryDirectory(prefix="gpumd_qhc_") as temp:
        root = Path(temp)
        streams = []
        for width in (1, 4):
            path = root / f"nve_{width}"
            prepare(path)
            run(exe, path, COMMON + ["ensemble nve", QHC + " temperature 310", "run 50"], width)
            header, temperature, values = result(path)
            assert temperature == 310 and header["replay_backend"].lower() == backend
            assert int(header["replay_batch_width"]) == width
            streams.append(values)
            check_numpy(path, header, temperature, values)
            if not args.wpe:
                wide = root / f"nve_wide_{width}"
                prepare(wide)
                m = MODEL.read_text().splitlines()
                v = m[6:]
                assert len(v) == 2372
                expanded = (["nep4_charge1 3 C H O"] + m[1:6] + v[:990] + v[:1982] +
                            [v[1982 + i * 4 + a * 2 + b] for i in range(90)
                             for a in (0, 0, 1) for b in (0, 0, 1)] + v[-30:])
                (wide / "nep.txt").write_text("\n".join(expanded) + "\n")
                run(exe, wide, COMMON + ["ensemble nve", QHC + " temperature 310", "run 50"], width)
                _, _, wide_values = result(wide)
                assert wide_values.shape == values.shape
                assert relative(wide_values[:, :3], values[:, :3]) < 2e-4
                assert relative(wide_values[:, 3:], values[:, 3:]) < 2e-4
                assert relative(np.loadtxt(wide / "qhc.out")[:, 1:],
                                np.loadtxt(path / "qhc.out")[:, 1:]) < 2e-4
        assert relative(streams[0][:, :3], streams[1][:, :3]) < 2e-4

        if not args.wpe:
            averaged = []
            for order in (("nep.txt", "shifted.txt"), ("shifted.txt", "nep.txt")):
                path = root / ("average_" + order[0].split(".")[0])
                prepare(path)
                model = MODEL.read_text().splitlines()
                model[6 + 1981] = str(float(model[6 + 1981]) + 2)
                (path / "shifted.txt").write_text("\n".join(model) + "\n")
                run(exe, path, [f"potential {name}" for name in order] + COMMON[1:] +
                    ["ensemble nve", QHC + " temperature 310", "dump_observer average 100 100 0 0", "run 50"])
                averaged.append(result(path)[2])
            reference = streams[1]
            expected = reference[:, :3] - reference[:, 3:].reshape(len(reference), -1, 3).sum(axis=1)
            for values in averaged:
                assert relative(values[:, :3], expected) < 2e-4
                assert relative(values[:, 3:], reference[:, 3:]) < 2e-4
            assert relative(averaged[0][:, :3], averaged[1][:, :3]) < 2e-4
            assert relative(averaged[0][:, :3], reference[:, :3]) > 1e-5

        path = root / "nve_batch"
        prepare(path, False)
        (path / "inputs").mkdir()
        for i in range(2):
            (path / "inputs" / f"{i}.xyz").write_text(water().replace("1.957200", str(1.9572 + i * .01), 1))
        run(exe, path, [f"nve_batch 2 inputs 310 {backend}"] + COMMON +
            ["ensemble nve", QHC, "run 50"])
        batch = [result(path, f"_file_{i}") for i in range(2)]
        assert all(t == 310 and h["replay_backend"].lower() == backend for h, t, _ in batch)
        assert relative(batch[0][2], batch[1][2]) > 1e-8

        for mode in ("nvt", "pimd"):
            path = root / (mode + "_batch")
            prepare(path, False)
            for i in range(2):
                case = path / f"case_{i}"
                case.mkdir()
                structure = water().replace("1.957200", str(1.9572 + i * .01), 1)
                if mode == "nvt" and i == 1 and not args.wpe:
                    lines = structure.splitlines()
                    oxygen = [line for line in lines[2:] if line.startswith("O ")]
                    assert len(oxygen) == 27
                    structure = "\n".join(["27", lines[1]] + oxygen) + "\n"
                (case / "model.xyz").write_text(structure)
            if mode == "nvt":
                commands = [f"nvt_batch 2 . {backend}"] + COMMON + ["velocity 310 seed 42",
                    "ensemble nvt_lan 310 310 100", "batch_temperature case_1 320 320", QHC, "run 50"]
            else:
                commands = [f"pimd_batch 2 .{' wpe' if args.wpe else ''}"] + COMMON + ["seed 42",
                    "ensemble pimd 4 310 310 100", "run 3", "ensemble trpmd 4", QHC, "run 50"]
            run(exe, path, commands)
            batch = [result(path / f"case_{i}") for i in range(2)]
            assert [item[1] for item in batch] == ([310, 320] if mode == "nvt" else [310, 310])
            assert all(item[0]["replay_backend"].lower() == backend for item in batch)
            if mode == "nvt" and not args.wpe:
                assert relative(batch[0][2][:, :3], batch[1][2][:, :3]) > 1e-8
                assert int(batch[1][0]["effective_rank"]) == 0
                assert np.all(np.fromstring(batch[1][0]["beta_species"], sep=" ") == 0)
                full_water = root / "nvt_full_water"
                prepare(full_water, False)
                for i in range(2):
                    case = full_water / f"case_{i}"
                    case.mkdir()
                    (case / "model.xyz").write_text(water().replace("1.957200", str(1.9572 + i * .01), 1))
                run(exe, full_water, commands)
                water_batch = [result(full_water / f"case_{i}")[2] for i in range(2)]
                assert relative(water_batch[0], water_batch[1]) > 1e-8
            else:
                assert relative(batch[0][2], batch[1][2]) > 1e-8

        if not args.wpe:
            path = root / "ilp"
            path.mkdir()
            fixtures = Path(__file__).resolve().parent / "fixtures"
            shutil.copyfile(fixtures / "systems" / "bilayer_graphene_primitive.xyz", path / "model.xyz")
            shutil.copyfile(fixtures / "potentials" / "graphene_tersoff_ilp.txt", path / "ilp_tersoff.txt")
            shutil.copyfile(fixtures / "potentials" / "graphene_tersoff_1988_params.txt", path / "tersoff_params.txt")
            run(exe, path, ["replicate 7 5 1", "potential ilp_tersoff.txt tersoff_params.txt",
                "time_step 0.1", "ensemble nve", QHC + " temperature 310", "run 50"])
            header, _, _ = result(path)
            assert int(header["replay_batch_width"]) == 1

        checkpoint = source_ring(exe, root / "source", MODEL, water(), 4)
        original = checkpoint.read_text().splitlines()
        reference = water().splitlines()
        currents = []
        for name, shift in (("shift_ref", -.78 + 27 / 28), ("shift_cross", -.78)):
            path = root / name
            prepare(path)
            lines = original.copy()
            for i, line in enumerate(lines):
                if i % 83 < 2:
                    continue
                row, ref = line.split(), reference[i % 83].split()
                row[1:4], row[5:8] = ref[1:4], ref[4:7]
                row[1] = str((float(row[1]) + shift) % 13.5)
                if i % 83 == 4:
                    row[5] = "0.01"
                lines[i] = " ".join(row)
            (path / "initial.xyz").write_text("\n".join(lines) + "\n")
            run(exe, path, COMMON + ["read_pimd_restart initial.xyz", "ensemble rpmd 4 300",
                "dump_xyz 1 trajectory.xyz force precision double", QHC, "run 50"])
            header, temperature, values = result(path)
            assert temperature == 300 and header["replay_backend"].lower() == backend
            if name == "shift_cross":
                positions = np.array([float(rows[2][1]) for _, rows in xyz(path / "trajectory.xyz")])
                assert np.any(np.abs(np.diff(positions)) > 10), positions
            currents.append(values[:, :3])
        assert relative(*currents) < 2e-3

        path = root / "invalid_npt"
        prepare(path)
        log = run(exe, path, COMMON + ["ensemble npt_ber 300 300 100 0 50 1000", QHC, "run 50"], succeeds=False)
        assert "compute_qhc" in log and "fixed" in log.lower()
        print("QHC GPU regression passed:", backend)


if __name__ == "__main__":
    main()
