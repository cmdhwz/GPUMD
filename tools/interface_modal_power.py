"""Project one dump_interface_atoms window onto external real mass-weighted modes.

Reference NPZ: atom_id (N,), mass_amu (N,), equilibrium_A (N,3),
eigenvectors (M,3N), omega_rad_ps (M,); optional ifc3 (K,4), ifc4
(K,5), with fully expanded symmetric zero-based indices followed by the
derivative in eV/(sqrt(amu)*A)^n. Output is per-frame/per-mode, eV and eV/ps.
Optional --channels writes signed mean receiving-mode power grouped by sorted
partner indices. Optional fixed-string NPZ arrays mode_side and mode_branch add
labels for --grouped, which sums signed powers by target labels and sorted
partner-label multiset. Labels are supplied by the user; these are not event rates.
Forces include all contributions in
the dump; residuals are not lifetimes,
quantum occupations, or cross-plane fluxes. Eigenvectors and IFCs must describe
the selected window and equilibrium in the dump's unwrapped coordinate frame.
"""
import argparse
import itertools
import math
import re
from pathlib import Path
import warnings

import numpy as np

AMU_A2_PS2_EV = 1.0364269656262175e-4


def load_reference(path, with_channels=False):
    with np.load(path, allow_pickle=False) as data:
        required = ("atom_id", "mass_amu", "equilibrium_A", "eigenvectors", "omega_rad_ps")
        missing = set(required) - set(data.files)
        if missing:
            raise ValueError(f"missing reference arrays: {sorted(missing)}")
        labels = {name: np.asarray(data[name]) for name in ('mode_side', 'mode_branch') if name in data}
        arrays = {name: np.asarray(data[name]) for name in required}
        arrays.update({name: np.asarray(data[name]) for name in ("ifc3", "ifc4") if name in data})
    if any(np.iscomplexobj(a) or not np.issubdtype(a.dtype, np.number) for a in arrays.values()):
        raise ValueError("reference arrays must be real numeric values")
    ids = arrays["atom_id"]
    if ids.dtype.kind == "u" and np.any(ids > 2**53):
        raise ValueError("atom_id exceeds supported range")
    arrays["atom_id"] = np.asarray(ids, dtype=np.float64)
    for name in arrays:
        if name != "atom_id":
            arrays[name] = np.asarray(arrays[name], dtype=np.float64)
    ids, mass, equilibrium, modes, omega = (arrays[x] for x in required)
    if ids.ndim != 1 or ids.size == 0 or np.any(ids > 2**53) or not np.all(np.isfinite(ids)) or np.any(ids != np.floor(ids)) or np.any(ids < 0) or np.any(ids[1:] <= ids[:-1]):
        raise ValueError("atom_id must contain strictly increasing nonnegative integer IDs")
    n = ids.size
    if mass.shape != (n,) or equilibrium.shape != (n, 3) or modes.ndim != 2 or modes.shape[1] != 3*n or omega.shape != (modes.shape[0],) or modes.shape[0] == 0:
        raise ValueError("invalid reference array shapes")
    if any(not np.all(np.isfinite(a)) for a in (mass, equilibrium, modes, omega)) or np.any(mass <= 0) or np.any(omega < 0):
        raise ValueError("reference values must be finite, with positive masses and nonnegative frequencies")
    if np.iscomplexobj(modes) or not np.allclose(modes @ modes.T, np.eye(len(omega)), rtol=1e-7, atol=1e-7):
        raise ValueError("eigenvectors must have real orthonormal rows")
    if labels and len(labels) != 2:
        raise ValueError("mode_side and mode_branch must be provided together")
    for name, values in labels.items():
        if values.shape != (len(omega),) or values.dtype.kind not in "US":
            raise ValueError(f"{name} must be a one-dimensional fixed-string array of length M")
        try:
            values = [value.decode('ascii') if isinstance(value, bytes) else str(value) for value in values]
        except UnicodeDecodeError as error:
            raise ValueError(f"invalid {name} label") from error
        if any(not re.fullmatch(r'[A-Za-z0-9_-]+', value, flags=re.ASCII) for value in values):
            raise ValueError(f"invalid {name} label")
        arrays[name] = values
    for order in (3, 4):
        name = f"ifc{order}"
        if name not in arrays:
            continue
        a = arrays[name]
        if a.ndim != 2 or a.shape[1] != order + 1 or not np.all(np.isfinite(a)):
            raise ValueError(f"invalid {name} shape or values")
        indices = a[:, :order]
        if np.any(indices != np.floor(indices)) or np.any(indices < 0) or np.any(indices >= len(omega)):
            raise ValueError(f"invalid {name} mode index")
        entries = {tuple(row[:order].astype(int)): row[-1] for row in a}
        if len(entries) != len(a):
            raise ValueError(f"duplicate {name} indices")
        for key, value in entries.items():
            if any(p not in entries or not np.isclose(entries[p], value, rtol=1e-10, atol=0) for p in set(itertools.permutations(key))):
                raise ValueError(f"{name} must be fully expanded and symmetric")
        indices = indices.astype(np.intp)
        unique, groups = None, None
        if with_channels:
            keys = [tuple([int(row[0])] + sorted(map(int, row[1:]))) for row in indices]
            unique = sorted(set(keys))
            lookup = {key: i for i, key in enumerate(unique)}
            groups = np.array([lookup[key] for key in keys], dtype=np.intp)
        arrays[name] = (indices, a[:, -1].copy(), unique, groups)
    return arrays


def modal_power(q, qdot, ifc, order, channel_sum):
    if ifc is None:
        return np.full_like(q, np.nan)
    idx, coefficients, keys, groups = ifc
    force = np.zeros_like(q)
    factor = -1.0 / math.factorial(order - 1)
    terms = np.empty_like(coefficients)
    for frame in range(len(q)):
        np.copyto(terms, coefficients)
        for j in range(1, order):
            terms *= q[frame, idx[:, j]]
        force[frame] = np.bincount(idx[:, 0], weights=terms, minlength=q.shape[1])
        if channel_sum is not None:
            channel_sum += np.bincount(groups, weights=factor * qdot[frame, idx[:, 0]] * terms, minlength=len(keys))
    return factor * qdot * force


def process(dump, reference, output, block_frames=64, channels=None, grouped=None):
    if block_frames < 1:
        raise ValueError("block_frames must be positive")
    paths = [Path(dump).resolve(), Path(reference).resolve(), Path(output).resolve()]
    if channels is not None:
        paths.append(Path(channels).resolve())
    if grouped is not None:
        paths.append(Path(grouped).resolve())
    if len(set(paths)) != len(paths):
        raise ValueError("input and output paths must be distinct")
    if any(path.exists() for path in paths[2:]):
        raise FileExistsError("output already exists")
    use_channels = channels is not None or grouped is not None
    ref = load_reference(reference, use_channels)
    if grouped is not None and "mode_side" not in ref:
        raise ValueError("grouped output requires mode_side and mode_branch")
    if use_channels and not any(name in ref for name in ("ifc3", "ifc4")):
        raise ValueError("channels require at least one IFC table")
    ids = ref["atom_id"]
    n, m = len(ids), len(ref["omega_rad_ps"])
    sqrt_mass = np.sqrt(ref["mass_amu"])[:, None]
    eigenvectors = ref["eigenvectors"]
    omega2 = ref["omega_rad_ps"] ** 2
    previous_frame, previous_step, previous_time = -1, 0, -np.inf
    spacing = None
    channel_sums = ({order: np.zeros(len(ref[f"ifc{order}"][2])) for order in (3, 4)
                     if f"ifc{order}" in ref} if use_channels else {})
    created = []
    try:
        dest = open(paths[2], "x")
        created.append(paths[2])
        with dest, open(dump) as source:
            dest.write("# frame step time_ps mode Q Qdot F_modal harmonic_energy_eV residual_power_eV_ps P3_eV_ps P4_eV_ps leftover_eV_ps\n")
            while True:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="loadtxt: input contained no data")
                    warnings.filterwarnings("ignore", message="Input line .* contained no data")
                    block = np.loadtxt(source, max_rows=n * block_frames, ndmin=2)
                if block.size == 0:
                    break
                if block.shape[1] != 17 or block.shape[0] % n or not np.all(np.isfinite(block)):
                    raise ValueError("dump must contain finite 17-column complete frames")
                block = block.reshape(-1, n, 17)
                for frame in block:
                    if (frame[0, 0] != previous_frame + 1 or frame[0, 1] <= previous_step or
                        frame[0, 1] != np.floor(frame[0, 1]) or frame[0, 2] <= previous_time or
                        not np.all(frame[:, :3] == frame[0, :3]) or not np.array_equal(frame[:, 3], ids)):
                        raise ValueError("dump frames, steps, times, or atom IDs are inconsistent")
                    if use_channels and previous_frame >= 0:
                        dt = frame[0, 2] - previous_time
                        if spacing is None:
                            spacing = dt
                        elif not np.isclose(dt, spacing, rtol=1e-7, atol=1e-12):
                            raise ValueError("channels require uniformly spaced times")
                    previous_frame, previous_step, previous_time = frame[0, :3]
                q = ((block[:, :, 7:10] - ref["equilibrium_A"]) * sqrt_mass).reshape(-1, 3*n) @ eigenvectors.T
                qdot = (block[:, :, 10:13] * sqrt_mass).reshape(-1, 3*n) @ eigenvectors.T
                force = (block[:, :, 13:16] / sqrt_mass).reshape(-1, 3*n) @ eigenvectors.T
                energy = 0.5 * AMU_A2_PS2_EV * (qdot*qdot + q*q*omega2)
                residual = qdot * (force + AMU_A2_PS2_EV * q * omega2)
                p3 = modal_power(q, qdot, ref.get("ifc3"), 3, channel_sums.get(3) if use_channels else None)
                p4 = modal_power(q, qdot, ref.get("ifc4"), 4, channel_sums.get(4) if use_channels else None)
                leftover = residual - p3 - p4
                count = len(block)
                prefix = np.repeat(block[:, 0, :3], m, axis=0)
                values = np.column_stack((prefix, np.tile(np.arange(m), count), q.ravel(), qdot.ravel(), force.ravel(), energy.ravel(), residual.ravel(), p3.ravel(), p4.ravel(), leftover.ravel()))
                np.savetxt(dest, values, fmt=["%d", "%d", "%.17g", "%d"] + ["%.17g"] * 8)
            if previous_frame < 0:
                raise ValueError("dump has no frames")
        if use_channels and spacing is None:
            raise ValueError("channels require at least two uniformly spaced frames")
        if channels is not None:
            dest = open(channels, "x")
            created.append(Path(channels).resolve())
            with dest:
                dest.write("# order target partner1 partner2 partner3 mean_power_eV_ps\n")
                for order, sums in channel_sums.items():
                    for key, value in zip(ref[f"ifc{order}"][2], sums):
                        partners = list(key[1:]) + ([-1] if order == 3 else [])
                        dest.write(f"{order} {key[0]} {' '.join(map(str, partners))} {value / (previous_frame + 1):.17g}\n")
        if grouped is not None:
            totals = {}
            for order, sums in channel_sums.items():
                for key, value in zip(ref[f"ifc{order}"][2], sums):
                    label = lambda i: (ref["mode_side"][i], ref["mode_branch"][i])
                    group = (order, label(key[0]), tuple(sorted(label(i) for i in key[1:])))
                    totals[group] = totals.get(group, 0.0) + value
            dest = open(grouped, "x")
            created.append(Path(grouped).resolve())
            with dest:
                dest.write("# order target_side target_branch partner_side_branch_multiset mean_power_eV_ps\n")
                for (order, target, partners), value in sorted(totals.items()):
                    partner_text = ",".join(f"{side}:{branch}" for side, branch in partners)
                    dest.write(f"{order}\t{target[0]}\t{target[1]}\t{partner_text}\t{value / (previous_frame + 1):.17g}\n")
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump")
    parser.add_argument("reference")
    parser.add_argument("output")
    parser.add_argument("--block-frames", type=int, default=64)
    parser.add_argument("--channels", help="write signed time-mean IFC partner powers")
    parser.add_argument("--grouped", help="write signed time-mean powers grouped by mode labels")
    args = parser.parse_args()
    process(args.dump, args.reference, args.output, args.block_frames, args.channels, args.grouped)


if __name__ == "__main__":
    main()
