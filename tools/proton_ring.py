#!/usr/bin/env python3
"""Summarize the compact proton-ring NetCDF file."""
import argparse
import json
import itertools
import re
from bisect import bisect_right
from pathlib import Path

import numpy as np


def prepare(xyz, output, oho, ohcl, contact=None):
    with open(xyz, encoding="utf-8") as source:
        n = int(source.readline())
        header = source.readline()
        cell_match = re.search(r'Lattice="([^"]+)"', header)
        prop_match = re.search(r'Properties=([^\s]+)', header)
        pbc_match = re.search(r'pbc="([^"]+)"', header, re.IGNORECASE)
        if not cell_match or not prop_match:
            raise ValueError("extended XYZ needs Lattice and Properties")
        cell = np.array([float(x) for x in cell_match.group(1).split()]).reshape(3, 3)
        fields = prop_match.group(1).split(":")
        offsets, count = {}, 0
        for name, kind, size in zip(fields[::3], fields[1::3], fields[2::3]):
            offsets[name] = (count, int(size))
            count += int(size)
        if offsets.get("species", (None, 0))[1] != 1 or offsets.get("pos", (None, 0))[1] != 3:
            raise ValueError("species and three Cartesian positions are required")
        records = [source.readline().split() for _ in range(n)]
        if any(len(row) < count for row in records):
            raise ValueError("truncated XYZ")
        symbols = np.array([row[offsets["species"][0]] for row in records])
        k = offsets["pos"][0]
        positions = np.array([[float(x) for x in row[k:k+3]] for row in records])
        periodic = np.array([v.upper() == "T" for v in pbc_match.group(1).split()]
                            if pbc_match else [True, True, True])
    if len(periodic) != 3 or not np.isfinite(positions).all():
        raise ValueError("invalid geometry")
    if np.any(symbols == "Cl") and ohcl is None:
        raise ValueError("Cl present, supply calibrated --ohcl bounds")
    geometry = {"OHO": oho}
    if ohcl is not None:
        geometry["OHCl"] = ohcl
    if contact is not None and (ohcl is None or not all(np.isfinite(contact)) or
                                not (0 < contact[0] < contact[1] and 0 <= contact[2] <= 180)):
        raise ValueError("contact requires --ohcl and 0 < enter < exit, angle in [0,180]")
    for bounds in geometry.values():
        if not (0 < bounds[0] < bounds[1] and bounds[2] > 0
                and 0 <= bounds[3] <= 180 and bounds[4] >= 0):
            raise ValueError("invalid geometric bounds")
    inverse = np.linalg.inv(cell)
    shifts = np.array(list(itertools.product(*[(-1, 0, 1) if p else (0,)
                                                 for p in periodic])))
    ends = np.flatnonzero(np.isin(symbols, ["O", "Cl"]))
    hydrogens = np.flatnonzero(symbols == "H")
    if not len(hydrogens) or not np.any(symbols == "O"):
        raise ValueError("structure requires both H and O atoms")
    rows = []
    for h in hydrogens:
        fractional = (positions[ends] - positions[h]) @ inverse
        fractional -= np.where(periodic, np.rint(fractional), 0)
        images = (fractional[:, None, :] - shifts[None, :, :]) @ cell
        norms = np.sum(images * images, axis=2)
        vectors = images[np.arange(len(ends)), np.argmin(norms, axis=1)]
        distances = np.linalg.norm(vectors, axis=1)
        near = np.flatnonzero(distances <= max(v[1] for v in geometry.values()))
        candidates = []
        for j, k in itertools.combinations(near, 2):
            a, b = int(ends[j]), int(ends[k])
            if symbols[a] == symbols[b] == "Cl":
                continue
            channel = "OHO" if symbols[a] == symbols[b] == "O" else "OHCl"
            if channel not in geometry:
                continue
            lo, hi, rho, angle, gap = geometry[channel]
            va, vb = vectors[j], vectors[k]
            edge = vb - va
            length, da, db = np.linalg.norm(edge), distances[j], distances[k]
            edge_fraction = (positions[b] - positions[a]) @ inverse
            edge_fraction -= np.where(periodic, np.rint(edge_fraction), 0)
            edge_images = (edge_fraction[None, :] - shifts) @ cell
            shortest = np.min(np.linalg.norm(edge_images, axis=1))
            if length > shortest + 1e-8:
                continue
            if min(length, da, db) <= 1e-12 or not lo <= length <= hi:
                continue
            projection = -np.dot(va, edge) / length
            perpendicular = np.linalg.norm(va + projection * edge / length)
            cosine = np.dot(va, vb) / (da * db)
            if not 0 <= projection <= length or perpendicular > rho or cosine > np.cos(np.radians(angle)):
                continue
            if channel == "OHCl" and symbols[a] == "Cl":
                a, b = b, a
            candidates.append((da + db - length, a, b, channel, gap))
        candidates.sort()
        if not candidates:
            rows.append([int(h), -1, -1, "missing"])
        elif len(candidates) > 1 and candidates[1][0] - candidates[0][0] < max(
                candidates[0][4], candidates[1][4]):
            rows.append([int(h), -1, -1, "ambiguous"])
        else:
            _, a, b, channel, _ = candidates[0]
            rows.append([int(h), a, b, channel])
    counts = {}
    for _, a, b, _ in rows:
        if a >= 0:
            key = tuple(sorted((a, b)))
            counts[key] = counts.get(key, 0) + 1
    for row in rows:
        if row[1] >= 0 and counts[tuple(sorted(row[1:3]))] > 1:
            row[1:] = [-1, -1, "conflict"]
    contents = ["proton_pairs_v1"]
    contents += ["geom " + kind + " " + " ".join(map(str, bounds))
                 for kind, bounds in geometry.items()]
    if contact is not None:
        contents.append("contact OHCl " + " ".join(map(str, contact)))
    contents += [f"{h} {a} {b}" if a >= 0 else f"{h} -1 -1 {status}"
                 for h, a, b, status in rows]
    with open(output, "x", encoding="utf-8") as dest:
        dest.write("\n".join(contents) + "\n")
    return {key: sum(row[3] == key for row in rows)
            for key in ("OHO", "OHCl", "missing", "ambiguous", "conflict")}


def summarize(path):
    import netCDF4
    with netCDF4.Dataset(path) as data:
        dt_fs = float(data.getncattr("time_step_fs"))
        interval = int(data.getncattr("sample_interval"))
        last_step = int(data.getncattr("last_step"))
        threshold = float(data.getncattr("delta_A"))
        ensemble = str(data.getncattr("ensemble"))
        if ensemble not in ("pimd", "rpmd", "trpmd"):
            raise ValueError("unknown ensemble")
        if not np.isfinite(dt_fs) or dt_fs <= 0 or interval <= 0:
            raise ValueError("invalid sampling metadata")
        pairs = np.asarray(data["pairs"][:])
        hist_c = np.asarray(data["centroid_hist"][:])
        hist_b = np.asarray(data["bead_hist"][:])
        stats = np.asarray(data["stats"][:])
        events = np.asarray(data["events"][:])
        moments = np.asarray(data["moments"][:])
        ohcl = np.asarray(data["ohcl_distance_hist"][:]) if "ohcl_distance_hist" in data.variables else None
        block_range = np.asarray(data["block_range"][:]) if "block_range" in data.variables else None
        block_valid = np.asarray(data["block_valid_steps"][:]) if "block_valid_steps" in data.variables else None
        clip_seen = np.asarray(data["clip_seen"][:]) if "clip_seen" in data.variables else None
        clip_events = np.asarray(data["clip_event"][:]) if "clip_event" in data.variables else None
        nearest_id = np.asarray(data["event_nearest_id"][:]) if "event_nearest_id" in data.variables else None
        nearest_distance = np.asarray(data["event_nearest_distance"][:]) if "event_nearest_distance" in data.variables else None
        try:
            contact_enabled = bool(data.getncattr("contact")[3])
        except (AttributeError, KeyError):
            contact_enabled = False
        complete = bool(data.getncattr("complete"))
    if (hist_c.shape != hist_b.shape or hist_c.shape[0] != len(pairs)
            or stats.shape != (len(pairs), 8)):
        raise ValueError("inconsistent pair and histogram dimensions")
    report = {"dt_fs": dt_fs, "sample_interval_steps": interval,
              "last_step": last_step, "complete": complete, "ensemble": ensemble,
              "channels": {}}
    for channel, name in ((0, "OHO"), (1, "OHCl")):
        mask = pairs[:, 3] == channel
        if not mask.any():
            continue
        ids = np.flatnonzero(mask)
        ev = events[np.isin(events[:, 0], ids)] if events.size else np.empty((0, 10), int)
        valid = stats[mask, 0].sum()
        d = {"pairs": int(mask.sum()), "valid_frames": int(valid),
             "invalid_frames": int(stats[mask, 1].sum()),
             "centroid_hist": hist_c[mask].sum(axis=0).tolist(),
             "bead_hist": hist_b[mask].sum(axis=0).tolist(),
             "mean_endpoint_distance_A": float(moments[mask, 0].sum() / valid) if valid else None,
             "mean_bead_delta_variance_A2": float(moments[mask, 1].sum() / valid) if valid else None}
        if nearest_id is not None and nearest_distance is not None:
            if nearest_id.shape != (len(events), 2) or nearest_distance.shape != nearest_id.shape:
                raise ValueError("inconsistent event ion dimensions")
            selected = np.isin(events[:, 0], ids)
            d["event_nearest_ions"] = {}
            for k, ion in enumerate(("Na", "Cl")):
                distances = nearest_distance[selected, k]
                present = (nearest_id[selected, k] >= 0) & np.isfinite(distances)
                d["event_nearest_ions"][ion] = {"observed": int(present.sum()),
                    "mean_distance_A": float(distances[present].mean()) if present.any() else None}
        if name == "OHCl" and ohcl is not None:
            d["oh_hcl_joint_samples"] = int(ohcl.sum())
        if name == "OHCl" and ensemble in ("rpmd", "trpmd") and contact_enabled:
            d["contacts_completed"] = int((ev[:, 5] == 7).sum())
            d["contacts_interrupted"] = int((ev[:, 5] == 8).sum())
            d["contacts_censored"] = int((ev[:, 5] == 9).sum())
        if name == "OHO":
            distribution = hist_c[mask].sum(axis=0)
            left_edge, right_edge = (2 - threshold) * 50, (2 + threshold) * 50
            if (0 <= threshold < 2 and abs(left_edge - round(left_edge)) < 1e-5
                    and abs(right_edge - round(right_edge)) < 1e-5):
                left_bin, right_bin = 1 + round(left_edge), 1 + round(right_edge)
                d["centroid_left_count"] = int(distribution[:left_bin].sum())
                d["centroid_right_count"] = int(distribution[right_bin:].sum())
                d["left_right_definition"] = f"histogram split at +/-{threshold:g} A"
            else:
                d["left_right_definition"] = "threshold falls inside a bin; exact counts unavailable"
            channel_good = stats[mask, 7].sum()
            d["strict_channel_good_frames"] = int(channel_good)
            d["strict_channel_coverage"] = float(channel_good / valid) if valid else None
            d["two_well_fraction"] = float(stats[mask, 2].sum() / channel_good) if channel_good else None
            d["centered_fraction"] = float(stats[mask, 3].sum() / channel_good) if channel_good else None
        if name == "OHO" and ensemble in ("rpmd", "trpmd"):
            success = int((ev[:, 5] == 1).sum())
            returns = int((ev[:, 5] == 2).sum())
            d["success"] = success
            d["return"] = returns
            d["interrupted_attempts"] = int((ev[:, 5] == 3).sum())
            d["observation_gap_starts"] = int(np.isin(ev[:, 5], [3, 6]).sum())
            d["success_fraction"] = success / (success + returns) if success + returns else None
            exposure_ps = float(stats[mask, 4].sum()) * dt_fs / 1000
            d["valid_exposure_ps"] = exposure_ps
            d["completed_attempts_per_ps"] = (success + returns) / exposure_ps if exposure_ps else None
            d["success_per_ps"] = success / exposure_ps if exposure_ps else None
            d["left_residence_ps"] = float(stats[mask, 5].sum()) * dt_fs / 1000
            d["right_residence_ps"] = float(stats[mask, 6].sum()) * dt_fs / 1000
            # Restrict each denominator to intervals fully observed or with a
            # confirmed reversal before the end of that interval.
            d["back_hops"] = back_hops(ev, dt_fs, last_step - last_step % interval)
            if block_range is None or block_valid is None:
                d["blocks"] = event_blocks(ev, dt_fs, last_step, 5000)
            d["residence_survival"] = residence_survival(ev, dt_fs, last_step - last_step % interval)
        if block_range is not None and block_valid is not None:
            if block_range.ndim != 2 or block_range.shape[1] != 2 or block_valid.shape != block_range.shape:
                raise ValueError("inconsistent block dimensions")
            d["blocks"] = []
            for (start, end), valid_steps in zip(block_range, block_valid[:, channel]):
                exposure = float(valid_steps) * dt_fs / 1000
                block = {"first_step": int(start), "last_step": int(end), "exposure_ps": exposure}
                if name == "OHO" and ensemble in ("rpmd", "trpmd"):
                    rows = ev[(ev[:, 4] >= start) & (ev[:, 4] <= end)]
                    block.update(success=int((rows[:, 5] == 1).sum()),
                                 **{"return": int((rows[:, 5] == 2).sum()),
                                    "interrupted": int((rows[:, 5] == 3).sum()),
                                    "success_per_ps": float((rows[:, 5] == 1).sum()) / exposure if exposure else None})
                d["blocks"].append(block)
        report["channels"][name] = d
    if ensemble in ("rpmd", "trpmd"):
        report["neighbor_event_delays"] = neighbor_delays(pairs, events, dt_fs)
    if clip_seen is not None and ensemble in ("rpmd", "trpmd"):
        if clip_seen.shape != (3,):
            raise ValueError("invalid clip counts")
        report["examples"] = {name: {"seen": int(clip_seen[i]),
            "retained": int((clip_events[:, 3] == outcome).sum()) if clip_events is not None else 0}
            for i, (name, outcome) in enumerate((("success", 1), ("return", 2), ("contact", 7)))
            if name != "contact" or contact_enabled}
    return report


def event_blocks(events, dt_fs, last_step, width_fs):
    # The file stores only whole-run exposure, so block rates are unavailable.
    n = int(np.ceil(last_step * dt_fs / width_fs))
    blocks = [{"start_fs": i * width_fs, "end_fs": min((i + 1) * width_fs, last_step * dt_fs),
               "success": 0, "return": 0, "interrupted": 0, "exposure_ps": None}
              for i in range(n)]
    for event in events:
        index = min(int(event[4] * dt_fs / width_fs), n - 1)
        if index < 0:
            continue
        key = {1: "success", 2: "return", 3: "interrupted"}.get(event[5])
        if key:
            blocks[index][key] += 1
    return blocks


def residence_survival(events, dt_fs, last_step):
    durations = {-1: [], 1: []}
    for pair in np.unique(events[:, 0]) if len(events) else ():
        rows = events[events[:, 0] == pair]
        rows = rows[np.argsort(rows[:, 4], kind="stable")]
        start, state = None, None
        for row in rows:
            kind, step = row[5], row[4]
            if kind in (3, 5, 6):
                if start is not None:
                    durations[state].append(((step - start) * dt_fs, False))
                    start, state = None, None
            elif kind == 1:
                if start is not None:
                    durations[state].append(((step - start) * dt_fs, True))
                start, state = step, -int(row[6])
        if start is not None:
            durations[state].append(((last_step - start) * dt_fs, False))
    result = {}
    for state, values in durations.items():
        counts = {}
        for duration, observed in values:
            outcome = counts.setdefault(duration, [0, 0])
            outcome[0 if observed else 1] += 1
        at_risk, survival, curve = len(values), 1.0, []
        for duration, (transfers, censored) in sorted(counts.items()):
            if transfers:
                survival *= 1.0 - transfers / at_risk
            curve.append({"time_fs": duration, "at_risk": at_risk, "transfers": transfers,
                          "censored": censored, "survival": survival})
            at_risk -= transfers + censored
        result["left" if state == -1 else "right"] = curve
    return result


def neighbor_delays(pairs, events, dt_fs):
    # Only confirmed O-H-O events are associated; common atom must be oxygen.
    buckets = {}
    gap_steps = {}
    for event in events:
        pair = int(event[0])
        if event[5] in (3, 6):
            gap_steps.setdefault(pair, []).append(int(event[4]))
        if event[5] != 1 or pairs[pair, 3] != 0:
            continue
        for oxygen in pairs[pair, 1:3]:
            buckets.setdefault(int(oxygen), []).append((int(event[4]), pair))
    for values in gap_steps.values():
        values.sort()
    bins = np.array([0, 1, 2, 5, 10, 20, 50, 100, 200], dtype=float)
    counts = np.zeros(len(bins) - 1, dtype=np.int64)
    for rows in buckets.values():
        rows.sort()
        for i, (step, source) in enumerate(rows):
            for j in range(i + 1, len(rows)):
                later, target = rows[j]
                delay = (later - step) * dt_fs
                if delay >= bins[-1]:
                    break
                if source == target:
                    continue
                if any(bisect_right(gap_steps.get(p, []), step) <
                       bisect_right(gap_steps.get(p, []), later) for p in (source, target)):
                    continue
                index = np.searchsorted(bins, delay, side="right") - 1
                counts[index] += 1
    return {"lag_edges_fs": bins.tolist(), "counts": counts.tolist(),
            "selection": "confirmed OHO transfers sharing an oxygen; gap-crossing pairs excluded"}


def back_hops(events, dt_fs, last_sample_step):
    result = {}
    for window_fs in (1, 5, 10, 50, 100):
        eligible = reversed_count = censored = 0
        for pair in np.unique(events[:, 0]) if len(events) else ():
            rows = events[events[:, 0] == pair]
            rows = rows[np.argsort(rows[:, 4], kind="stable")]
            for i, row in enumerate(rows):
                if row[5] != 1:
                    continue
                cutoff = row[4] + window_fs / dt_fs
                reversed_at = None
                gap_at = None
                for following in rows[i + 1:]:
                    if following[4] > cutoff:
                        break
                    if following[5] in (3, 5, 6):
                        gap_at = following[4]
                        break
                    if following[5] == 1 and following[6] == -row[6]:
                        reversed_at = following[4]
                        break
                if reversed_at is not None:
                    eligible += 1
                    reversed_count += 1
                elif gap_at is not None or cutoff > last_sample_step:
                    censored += 1
                else:
                    eligible += 1
        result[str(window_fs)] = {"eligible": eligible, "reversed": reversed_count,
                                  "censored": censored,
                                  "probability": reversed_count / eligible if eligible else None}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    summary = commands.add_parser("summary")
    summary.add_argument("input", type=Path)
    pair = commands.add_parser("prepare")
    pair.add_argument("xyz", type=Path)
    pair.add_argument("output", type=Path)
    pair.add_argument("--oho", nargs=5, type=float, default=(2.2, 2.65, 0.8, 120, 0.02),
                      metavar=("RMIN", "RMAX", "RHO", "ANGLE", "GAP"))
    pair.add_argument("--ohcl", nargs=5, type=float,
                      metavar=("RMIN", "RMAX", "RHO", "ANGLE", "GAP"))
    pair.add_argument("--contact", nargs=3, type=float, metavar=("ENTER", "EXIT", "ANGLE"))
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare(args.xyz, args.output, args.oho, args.ohcl, args.contact), indent=2))
        return
    print(json.dumps(summarize(args.input), indent=2))


if __name__ == "__main__":
    main()
