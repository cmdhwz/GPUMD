"""Continuum-MD pre-equilibration helper for long NEMD heterostructures.

Subcommands:
  init   - Solve 1D thermal resistance network to generate target T(z) profile
           (and optional pre-strained model.xyz to suppress longitudinal stress waves).
  update - Read GPUMD profile.out and local_flux_series from a short free heat_lan run,
           fit effective (kappa_left, kappa_right, G_int), and write updated T(z).
  check  - Evaluate quantitative steady-state criteria on flux, bath power, and stress.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def solve_profile(z_lo, z_hi, z_if, t_hot, t_cold, k_left, k_right, g_int, n_bins):
    """Solve 1D series thermal resistance network with Kapitza jump at z_if.

    Units: lengths in A, k in W/(m*K), G_int in GW/(m^2*K).
    Convert k to GW/(A*K): 1 W/(m*K) = 1e-19 GW/(A*K);
    or consistently use nm: L_nm = L_A * 0.1, k [W/m/K] -> G = k / L_m = k / (L_A * 1e-10) [W/m^2/K] = k / (L_A * 0.1) [GW/m^2/K].
    """
    if (not np.all(np.isfinite([z_lo, z_hi, z_if, t_hot, t_cold, k_left, k_right, g_int])) or
            not z_lo < z_if < z_hi or not t_hot > t_cold > 0 or min(k_left, k_right, g_int) <= 0 or n_bins < 2):
        raise ValueError("invalid geometry, temperatures (need T_hot > T_cold > 0), conductivity, conductance or bin count")
    r_left = (z_if - z_lo) * 0.1 / k_left     # K * m^2 / GW
    r_right = (z_hi - z_if) * 0.1 / k_right   # K * m^2 / GW
    r_int = 1.0 / g_int                       # K * m^2 / GW
    j_gw_m2 = (t_hot - t_cold) / (r_left + r_int + r_right)
    t_if_lo = t_hot - j_gw_m2 * r_left
    t_if_hi = t_if_lo - j_gw_m2 * r_int

    n_left = min(n_bins - 1, max(1, int(round(n_bins * (z_if - z_lo) / (z_hi - z_lo)))))
    n_right = n_bins - n_left
    edges_l = np.linspace(z_lo, z_if, n_left + 1)
    edges_r = np.linspace(z_if, z_hi, n_right + 1)
    rows = []
    for a, b in zip(edges_l[:-1], edges_l[1:]):
        mid = 0.5 * (a + b)
        t = t_hot + (t_if_lo - t_hot) * ((mid - z_lo) / (z_if - z_lo))
        rows.append((a, b, t))
    for a, b in zip(edges_r[:-1], edges_r[1:]):
        mid = 0.5 * (a + b)
        t = t_if_hi + (t_cold - t_if_hi) * ((mid - z_if) / (z_hi - z_if))
        rows.append((a, b, t))
    return rows, j_gw_m2, t_if_lo, t_if_hi


def write_profile(path, rows, header_comment=""):
    lines = []
    if header_comment:
        lines.append(f"# {header_comment}")
    lines.append("# z_lo_A z_hi_A T_target_K")
    for a, b, t in rows:
        lines.append(f"{a:.8f} {b:.8f} {t:.6f}")
    Path(path).write_text("\n".join(lines) + "\n")


def apply_prestrain_xyz(src_xyz, dst_xyz, z_lo, z_hi, z_if, t_hot, t_cold,
                        t_if_lo, t_if_hi, t_ref, alpha_left, alpha_right):
    """Apply length-conserving 1D thermoelastic pre-strain along z."""
    lines = Path(src_xyz).read_text().splitlines()
    n_atoms = int(lines[0].strip())
    comment = lines[1]
    species = []
    tails = []
    coords = np.zeros((n_atoms, 3), dtype=np.float64)
    for i in range(n_atoms):
        parts = lines[2 + i].split()
        species.append(parts[0])
        coords[i] = [float(parts[1]), float(parts[2]), float(parts[3])]
        tails.append(" ".join(parts[4:]))

    def temp_at(z):
        if z <= z_lo:
            return t_hot
        if z >= z_hi:
            return t_cold
        if z < z_if:
            return t_hot + (t_if_lo - t_hot) * ((z - z_lo) / (z_if - z_lo))
        return t_if_hi + (t_cold - t_if_hi) * ((z - z_if) / (z_hi - z_if))

    grid = np.linspace(z_lo, z_hi, 4001)
    dz = grid[1] - grid[0]
    strains = np.array([
        (alpha_left if g < z_if else alpha_right) * (temp_at(g) - t_ref)
        for g in grid
    ])
    # Enforce zero net length change between z_lo and z_hi
    strains -= strains.mean()
    disp = np.zeros_like(grid)
    disp[1:] = np.cumsum(0.5 * (strains[:-1] + strains[1:]) * dz)

    z = coords[:, 2]
    shift = np.interp(z, grid, disp, left=0.0, right=0.0)
    coords[:, 2] = z + shift

    out = [str(n_atoms), comment]
    for s, (x, y, zz), tail in zip(species, coords, tails):
        if tail:
            out.append(f"{s} {x:.10f} {y:.10f} {zz:.10f} {tail}")
        else:
            out.append(f"{s} {x:.10f} {y:.10f} {zz:.10f}")
    Path(dst_xyz).write_text("\n".join(out) + "\n")


def read_local_flux(prefix):
    meta = json.loads(Path(f"{prefix}_meta.json").read_text())
    steps = np.memmap(f"{prefix}_steps.bin", dtype="int64", mode="r")
    edges = np.asarray(meta["edges_A"], dtype=float)
    if (len(edges) < 2 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0) or
            len(steps) < 2 or np.any(np.diff(steps) <= 0)):
        raise ValueError("invalid flux edges or steps")
    n_bins = len(edges) - 1
    vals = np.memmap(f"{prefix}.bin", dtype="float64", mode="r").reshape(len(steps), n_bins, 2)
    return meta, np.asarray(steps), np.asarray(vals[:, :, 0] + vals[:, :, 1])


def late_profile(path, steps, dt_fs):
    arr = np.loadtxt(path, comments="#", ndmin=2)
    if arr.shape[1] < 19 or len(steps) < 8 or dt_fs <= 0:
        raise ValueError("insufficient profile or flux data")
    # Include only complete profile blocks within the late flux window.
    offsets = arr[:, 1] - arr[:, 0] * dt_fs / 1000
    if np.ptp(offsets) > max(1e-8, dt_fs / 1000):
        raise ValueError("profile and flux do not share a consistent step/time mapping")
    offset = float(np.median(offsets))
    start_steps = np.rint((arr[:, 2] - offset) * 1000 / dt_fs).astype(np.int64)
    arr = arr[(start_steps >= steps[len(steps) // 2]) & (arr[:, 0] <= steps[-1])]
    if len(np.unique(arr[:, 0])) < 5:
        raise ValueError("fewer than five matched late profile blocks")
    return arr, offset


def stable(values, tol, scale=None):
    values = np.asarray(values, dtype=float)
    if len(values) < 4 or not np.all(np.isfinite(values)):
        return False
    values = np.array([np.mean(block) for block in np.array_split(values, 4)])
    mean = float(np.mean(values))
    scale = abs(mean) if scale is None else scale
    if scale <= 1e-12:
        return False
    halves = np.array_split(values, 2)
    drift = abs(np.mean(halves[1]) - np.mean(halves[0]))
    se = np.std(values, ddof=1) / np.sqrt(len(values))
    return drift <= tol * scale and 2 * se <= tol * scale


def cmd_init(args):
    rows, j_est, t_if_lo, t_if_hi = solve_profile(
        args.z_lo, args.z_hi, args.z_if, args.T_hot, args.T_cold,
        args.kappa_left, args.kappa_right, args.G_int, args.bins
    )
    write_profile(args.out, rows, f"J_est={j_est:.6f} GW/m^2 T_if_lo={t_if_lo:.4f} T_if_hi={t_if_hi:.4f}")
    if args.src_xyz and args.dst_xyz:
        apply_prestrain_xyz(
            args.src_xyz, args.dst_xyz, args.z_lo, args.z_hi, args.z_if,
            args.T_hot, args.T_cold, t_if_lo, t_if_hi,
            0.5 * (args.T_hot + args.T_cold), args.alpha_left, args.alpha_right
        )
    print(f"Wrote {args.out}: J_est={j_est:.4f} GW/m^2, T_if=({t_if_lo:.2f} -> {t_if_hi:.2f}) K")


def cmd_update(args):
    meta, steps, j_bins = read_local_flux(args.flux_prefix)
    arr, offset = late_profile(args.profile, steps, meta["dt_fs"])
    start_step = round((np.min(arr[:, 2]) - offset) * 1000 / meta["dt_fs"])
    j_bins = j_bins[(steps >= start_step) &
                    (steps <= np.max(arr[:, 0]))]
    edges = np.asarray(meta["edges_A"], dtype=float)
    bath = arr[arr[:, 8] != 0]
    selected = np.array([lo >= max(args.z_lo, np.min(arr[:, 4])) and hi <= min(args.z_hi, np.max(arr[:, 5])) and
                         not np.any((bath[:, 4] < hi) & (bath[:, 5] > lo))
                         for lo, hi in zip(edges[:-1], edges[1:])])
    if selected.sum() < 2:
        raise ValueError("insufficient bulk flux bins within the requested range")
    j_bins = j_bins[:, selected]
    j_mean = float(j_bins.mean())
    if (not stable(j_bins.mean(axis=1), 0.2) or j_mean <= 0 or
            np.max(np.abs(j_bins.mean(axis=0) - j_mean)) > 0.2 * j_mean or
            not all(stable(j_bins[:, b], 0.2, j_mean) for b in range(j_bins.shape[1]))):
        raise ValueError("late flux is nonpositive, spatially incompatible, drifting or unresolved")
    bins = np.unique(arr[:, 3])
    z_c = np.array([arr[arr[:, 3] == b, 6].mean() for b in bins])
    temp = np.array([arr[arr[:, 3] == b, 13].mean() for b in bins])
    usable = np.array([np.all(arr[arr[:, 3] == b, 8:10] == 0) for b in bins])

    left_mask = (z_c >= args.z_lo) & (z_c < args.z_if) & np.isfinite(temp) & usable
    right_mask = (z_c >= args.z_if) & (z_c <= args.z_hi) & np.isfinite(temp) & usable
    if min(left_mask.sum(), right_mask.sum()) < 3:
        raise ValueError("need at least three non-bath, non-interface bins per side")
    fit_l, cov_l = np.polyfit(z_c[left_mask], temp[left_mask], 1, cov=True)
    fit_r, cov_r = np.polyfit(z_c[right_mask], temp[right_mask], 1, cov=True)
    sl_l, ic_l = fit_l
    sl_r, ic_r = fit_r

    t_if_lo_obs = sl_l * args.z_if + ic_l
    t_if_hi_obs = sl_r * args.z_if + ic_r
    dt_if = t_if_lo_obs - t_if_hi_obs
    x = np.array([args.z_if, 1.0])
    jump_se = np.sqrt(max(0, x @ (cov_l + cov_r) @ x))
    block_fits = []
    for step in np.unique(arr[:, 0]):
        block = arr[arr[:, 0] == step]
        fits = []
        for mask in (left_mask, right_mask):
            part = block[np.isin(block[:, 3], bins[mask])]
            if len(part) != mask.sum() or not np.all(np.isfinite(part[:, 13])):
                raise ValueError("insufficient complete temperature blocks")
            fits.append(np.polyfit(part[:, 6], part[:, 13], 1))
        block_fits.append([fits[0][0], fits[1][0], np.polyval(fits[0], args.z_if) - np.polyval(fits[1], args.z_if)])
    temporal_se = np.std(block_fits, axis=0, ddof=1) / np.sqrt(len(block_fits))
    floor = 1e-10 * max(1.0, np.max(np.abs(temp[np.isfinite(temp)])))
    if (sl_l >= -max(floor, 2 * np.sqrt(max(0, cov_l[0, 0])), 2 * temporal_se[0]) or
            sl_r >= -max(floor, 2 * np.sqrt(max(0, cov_r[0, 0])), 2 * temporal_se[1]) or
            dt_if <= max(floor, 2 * jump_se, 2 * temporal_se[2])):
        raise ValueError("temperature slopes or interface jump are invalid or unresolved")

    # k_eff [W/(m*K)] = -J [GW/m^2] / (dT/dz [K/A]) * 0.1
    k_left_eff = -j_mean / sl_l * 0.1
    k_right_eff = -j_mean / sl_r * 0.1
    g_int_eff = j_mean / dt_if

    rows, j_new, t_lo_new, t_hi_new = solve_profile(
        args.z_lo, args.z_hi, args.z_if, args.T_hot, args.T_cold,
        k_left_eff, k_right_eff, g_int_eff, args.bins
    )
    write_profile(args.out, rows, f"kL={k_left_eff:.3f} kR={k_right_eff:.3f} G={g_int_eff:.5f} J={j_new:.4f}")
    print(f"Effective params: k_L={k_left_eff:.3f} W/mK, k_R={k_right_eff:.3f} W/mK, G_int={g_int_eff:.5f} GW/m2K")
    print(f"Wrote {args.out}: updated J={j_new:.4f} GW/m^2, T_if=({t_lo_new:.2f} -> {t_hi_new:.2f}) K")


def cmd_check(args):
    meta, steps, j_bins = read_local_flux(args.flux_prefix)
    # Use second half of flux series to check flatness
    half = max(1, j_bins.shape[0] // 2)
    j_mean_per_bin = j_bins[half:].mean(axis=0)
    j_avg = float(j_mean_per_bin.mean())
    flatness = float(np.max(np.abs(j_mean_per_bin - j_avg)) / max(1e-9, abs(j_avg)))
    print(f"Flux mean: {j_avg:.4f} GW/m^2, bin flatness max|J_b-J|/J = {flatness:.4%}")
    ok = len(j_bins[half:]) >= 4 and np.all(np.isfinite(j_bins[half:])) and flatness < args.tol
    ok = ok and stable(j_bins[half:].mean(axis=1), args.tol)
    ok = ok and all(stable(j_bins[half:, b], args.tol, abs(j_avg)) for b in range(j_bins.shape[1]))
    if args.stress:
        s_rows = [l.split() for l in Path(args.stress).read_text().splitlines() if l.strip() and not l.startswith("#")]
        s_arr = np.array([[float(x) for x in r] for r in s_rows], dtype=np.float64)
        if s_arr.ndim != 2 or s_arr.shape[1] < 9 or not np.all(np.isfinite(s_arr[:, [0, 4, 5]])):
            raise ValueError("malformed stress data")
        s_arr = s_arr[(s_arr[:, 4] > 0) & (s_arr[:, 5] > 0)]
        if not len(s_arr) or not np.all(np.isfinite(s_arr[:, [0, 4, 5, 8]])):
            raise ValueError("insufficient finite stress data")
        max_blk = s_arr[:, 0].max()
        last = s_arr[s_arr[:, 0] == max_blk]
        szz_std = float(np.std(last[:, 8]))
        block_ids = np.unique(s_arr[:, 0])
        block_ids = block_ids[len(block_ids) // 2:]
        means = np.array([s_arr[s_arr[:, 0] == b, 8].mean() for b in block_ids])
        ok = ok and szz_std <= args.stress_tol_gpa and stable(means, args.tol, args.stress_tol_gpa / args.tol)
        print(f"Stress zz spatial std (last block): {szz_std:.4f} GPa")
    if args.profile:
        arr, _ = late_profile(args.profile, steps, meta["dt_fs"])
        blocks = [arr[arr[:, 0] == b] for b in np.unique(arr[:, 0])]
        times = np.array([b[0, 1] for b in blocks])
        duration = np.diff(times)
        if np.any(duration <= 0):
            raise ValueError("profile block times are not increasing")
        power = np.diff(np.array([[b[0, 17], b[0, 18]] for b in blocks]), axis=0) / duration[:, None]
        temp = np.array([np.mean(b[np.isfinite(b[:, 13]), 13]) for b in blocks])
        hot = np.array([np.mean(b[(b[:, 8].astype(int) & 1) != 0, 13]) for b in blocks])
        cold = np.array([np.mean(b[(b[:, 8].astype(int) & 2) != 0, 13]) for b in blocks])
        jumps = []
        for b in blocks:
            valid = b[(b[:, 8] == 0) & (b[:, 9] == 0) & np.isfinite(b[:, 13])]
            materials = np.unique(valid[:, 7])
            if len(materials) != 2:
                raise ValueError("profile needs two resolved materials for jump drift")
            left = valid[valid[:, 7] == materials[0]]
            right = valid[valid[:, 7] == materials[1]]
            if len(left) < 3 or len(right) < 3:
                raise ValueError("insufficient bulk bins for jump drift")
            if left[:, 6].mean() > right[:, 6].mean():
                left, right = right, left
            interface = (left[:, 5].max() + right[:, 4].min()) / 2
            jumps.append(np.polyval(np.polyfit(left[:, 6], left[:, 13], 1), interface) -
                         np.polyval(np.polyfit(right[:, 6], right[:, 13], 1), interface))
        balance = np.mean(power, axis=0)
        ok = ok and np.all(np.isfinite(power)) and balance[0] < 0 < balance[1]
        ok = ok and abs(sum(balance)) <= args.tol * max(abs(balance))
        ok = ok and all(stable(power[:, i], args.tol) for i in range(2))
        ok = ok and stable(temp, args.tol) and stable(hot, args.tol) and stable(cold, args.tol)
        ok = ok and j_avg > 1e-12 and np.mean(jumps) > 1e-10 * max(1.0, np.max(np.abs(temp)))
        ok = ok and stable(jumps, args.tol)
        for b in np.unique(arr[:, 3]):
            series = arr[arr[:, 3] == b, 13]
            if np.all(np.isfinite(series)):
                ok = ok and stable(series, args.tol)
        headers = {}
        for line in Path(args.profile).read_text().splitlines():
            fields = line.split()
            if len(fields) >= 3 and fields[0] == "#":
                headers[fields[1]] = fields[2:]
        pbc = headers.get("pbc", [])
        if headers.get("axis") == ["z"] and "cross_section_A2" in headers and len(pbc) == 3 and pbc[2] == "0":
            area = float(headers["cross_section_A2"][0])
            if not np.isfinite(area) or area <= 0:
                raise ValueError("invalid profile cross section")
            bath_flux = np.array([-balance[0], balance[1]]) * 1.602176634e4 / area
            ok = ok and np.all(np.abs(bath_flux - j_avg) <= args.tol * abs(j_avg))
            print("Compared area-normalized bath power with local flux")
        else:
            print("Bath power versus local flux not compared: geometry is unavailable or periodic")
        print("Profile: bath power balance and temperature drift checked")
    print("STATUS:", ("STEADY" if args.profile else "FLUX_ONLY_STEADY") if ok else "NOT_STEADY")
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("init")
    pi.add_argument("--z-lo", type=float, required=True)
    pi.add_argument("--z-hi", type=float, required=True)
    pi.add_argument("--z-if", type=float, required=True)
    pi.add_argument("--T-hot", type=float, required=True)
    pi.add_argument("--T-cold", type=float, required=True)
    pi.add_argument("--kappa-left", type=float, default=60.0)
    pi.add_argument("--kappa-right", type=float, default=45.0)
    pi.add_argument("--G-int", type=float, default=0.35)
    pi.add_argument("--bins", type=int, default=32)
    pi.add_argument("--out", default="profile_T.in")
    pi.add_argument("--src-xyz", default="")
    pi.add_argument("--dst-xyz", default="")
    pi.add_argument("--alpha-left", type=float, default=5.2e-6)
    pi.add_argument("--alpha-right", type=float, default=5.7e-6)

    pu = sub.add_parser("update")
    pu.add_argument("--profile", required=True)
    pu.add_argument("--flux-prefix", required=True)
    pu.add_argument("--z-lo", type=float, required=True)
    pu.add_argument("--z-hi", type=float, required=True)
    pu.add_argument("--z-if", type=float, required=True)
    pu.add_argument("--T-hot", type=float, required=True)
    pu.add_argument("--T-cold", type=float, required=True)
    pu.add_argument("--bins", type=int, default=32)
    pu.add_argument("--out", default="profile_T_next.in")

    pc = sub.add_parser("check")
    pc.add_argument("--flux-prefix", required=True)
    pc.add_argument("--stress", default="")
    pc.add_argument("--stress-tol-gpa", type=float, default=0.1)
    pc.add_argument("--profile", default="")
    pc.add_argument("--tol", type=float, default=0.05)

    args = p.parse_args()
    try:
        if args.cmd == "check" and (not np.isfinite(args.tol) or args.tol <= 0 or
                                    not np.isfinite(args.stress_tol_gpa) or args.stress_tol_gpa <= 0):
            raise ValueError("tolerances must be finite and positive")
        if args.cmd == "init":
            cmd_init(args)
        elif args.cmd == "update":
            cmd_update(args)
        elif args.cmd == "check":
            raise SystemExit(cmd_check(args))
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}")
        if args.cmd == "check":
            print("STATUS: NOT_STEADY")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
