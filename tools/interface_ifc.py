"""Project sparse Cartesian cubic and quartic forces onto real modes."""
import argparse
from pathlib import Path

import numpy as np

from interface_modal_power import AMU_A2_PS2_EV, load_reference
from interface_wave import frames


def load_ifcs(path, dofs):
    result = {}
    with np.load(path, allow_pickle=False) as data:
        for order in (3, 4):
            idx, val = np.asarray(data[f"indices{order}"]), np.asarray(data[f"values{order}"])
            if (idx.ndim != 2 or idx.shape[1] != order or idx.dtype.kind not in "iu" or
                    val.shape != (len(idx),) or val.dtype.kind not in "fiu" or
                    not np.all(np.isfinite(val)) or np.any(idx < 0) or np.any(idx >= dofs)):
                raise ValueError(f"invalid order-{order} IFC arrays")
            idx = idx.astype(np.int64)
            if np.any(idx[:, 1:] < idx[:, :-1]):
                raise ValueError("IFC indices must be sorted within each monomial")
            equal = np.ones(max(len(idx)-1, 0), dtype=bool)
            increasing = np.zeros_like(equal)
            for column in range(order):
                increasing |= equal & (idx[1:, column] > idx[:-1, column])
                equal &= idx[1:, column] == idx[:-1, column]
            if not np.all(increasing):
                raise ValueError("IFC monomials must be unique and lexicographically sorted")
            # Taylor coefficient is derivative divided by factorials of repeated indices.
            factors = np.ones(len(idx))
            run = np.ones(len(idx), dtype=int)
            for column in range(1, order):
                run = np.where(idx[:, column] == idx[:, column-1], run+1, 1)
                factors *= run
            result[order] = (idx, np.asarray(val, dtype=float) / factors)
    return result


def sparse_force(displacement, ifc, chunk, device="cpu"):
    if chunk < 1:
        raise ValueError("chunk must be positive")
    idx, coeff = ifc
    if device == "cpu":
        force = np.zeros_like(displacement)
        for start in range(0, len(idx), chunk):
            indices, values = idx[start:start + chunk], coeff[start:start + chunk]
            for target in range(idx.shape[1]):
                term = np.broadcast_to(-values, (len(displacement), len(values))).copy()
                for axis in range(idx.shape[1]):
                    if axis != target:
                        term *= displacement[:, indices[:, axis]]
                for frame in range(len(displacement)):
                    force[frame] += np.bincount(indices[:, target], weights=term[frame], minlength=force.shape[1])
        return force
    if device != "cuda":
        raise ValueError("device must be cpu or cuda")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch is unavailable")
    x = torch.as_tensor(displacement, dtype=torch.float64, device="cuda")
    force = torch.zeros_like(x)
    for start in range(0, len(idx), chunk):
        indices = torch.as_tensor(idx[start:start + chunk], device="cuda")
        values = torch.as_tensor(coeff[start:start + chunk], dtype=torch.float64, device="cuda")
        for target in range(idx.shape[1]):
            term = -values.expand(len(x), -1)
            for axis in range(idx.shape[1]):
                if axis != target:
                    term = term * x[:, indices[:, axis]]
            force.scatter_add_(1, indices[:, target].expand(len(x), -1), term)
    return force.cpu().numpy()


def process(dump, reference, ifcs, output, lambda4=1.0, block_frames=64, chunk=65536, device="cpu"):
    if not np.isfinite(lambda4) or not 0 <= lambda4 <= 1:
        raise ValueError("lambda4 must be finite and in [0, 1]")
    if block_frames < 1 or chunk < 1:
        raise ValueError("block_frames and chunk must be positive")
    paths = [Path(p).resolve() for p in (dump, reference, ifcs, output)]
    if len(set(paths)) != len(paths):
        raise ValueError("input and output paths must be distinct")
    ref = load_reference(reference)
    n, modes = len(ref["atom_id"]), ref["eigenvectors"]
    table = load_ifcs(ifcs, 3*n)
    root = np.repeat(np.sqrt(ref["mass_amu"]), 3)
    created = False
    try:
        with open(output, "x") as out:
            created = True
            out.write("# Cartesian IFC derivatives in eV/A^n; mode -1 is the sum over supplied modes\n")
            out.write(f"# lambda4 {lambda4:.17g}; residual is total minus harmonic; leftover = residual - P3 - P4\n")
            out.write("# frame step time_ps mode P3_eV_ps P4_eV_ps residual_eV_ps leftover_eV_ps\n")
            for block in frames(dump, ref["atom_id"], block_frames):
                x = (block[:, :, 7:10] - ref["equilibrium_A"]).reshape(-1, 3*n)
                velocity = block[:, :, 10:13].reshape(-1, 3*n)
                total_force = block[:, :, 13:16].reshape(-1, 3*n)
                q = (x * root) @ modes.T
                qdot = (velocity * root) @ modes.T
                total = (total_force / root) @ modes.T
                p3 = qdot * ((sparse_force(x, table[3], chunk, device) / root) @ modes.T)
                p4 = (qdot * ((lambda4 * sparse_force(x, table[4], chunk, device) / root) @ modes.T)
                      if lambda4 else np.zeros_like(p3))
                residual = qdot * (total + AMU_A2_PS2_EV * q * ref["omega_rad_ps"]**2)
                values = np.stack((p3, p4, residual, residual-p3-p4), axis=-1)
                values = np.concatenate((values, values.sum(axis=1, keepdims=True)), axis=1)
                if not np.all(np.isfinite(values)):
                    raise ValueError("non-finite projected power")
                count, m, _ = values.shape
                rows = np.column_stack((np.repeat(block[:, 0, :3], m, axis=0),
                                        np.tile(np.r_[np.arange(m-1), -1], count), values.reshape(-1, 4)))
                np.savetxt(out, rows, fmt=["%d", "%d", "%.17g", "%d"] + ["%.17g"]*4)
    except BaseException:
        if created:
            Path(output).unlink(missing_ok=True)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dump"); p.add_argument("reference"); p.add_argument("ifcs"); p.add_argument("output")
    p.add_argument("--lambda4", type=float, default=1.0)
    p.add_argument("--block-frames", type=int, default=64)
    p.add_argument("--chunk", type=int, default=65536)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args()
    process(a.dump, a.reference, a.ifcs, a.output, a.lambda4, a.block_frames, a.chunk, a.device)


if __name__ == "__main__":
    main()
