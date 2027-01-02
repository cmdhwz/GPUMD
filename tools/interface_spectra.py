"""Integrate GPUMD interface block spectra over a frequency band."""
import argparse
import csv
import math
import sys
from collections import defaultdict

KB = 1.380649e-23
AMU = 1.66053906660e-27


def read_spectra(path, required, keys, value):
    columns = None
    groups = defaultdict(list)
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("# columns "):
                columns = line.split()[2:]
                if not set(required).issubset(columns):
                    raise ValueError("unexpected spectrum columns")
            elif line.strip() and not line.lstrip().startswith("#"):
                if columns is None:
                    raise ValueError("missing columns header")
                fields = line.split()
                if len(fields) != len(columns):
                    raise ValueError("wrong number of columns")
                row = dict(zip(columns, fields))
                numbers = [float(row[name]) for name in ("omega_rad_ps", value, "block_start_ps", "block_end_ps")]
                if not all(math.isfinite(x) for x in numbers):
                    raise ValueError("non-finite spectrum data")
                key = tuple(row[name] for name in keys)
                groups[key].append((numbers[0], numbers[1], numbers[2], numbers[3]))
    if not groups:
        raise ValueError("no spectrum rows")
    reference = None
    for rows in groups.values():
        grid = [r[0] for r in rows]
        if len(grid) < 2 or grid[0] < 0 or any(b <= a for a, b in zip(grid, grid[1:])):
            raise ValueError("frequency grid must be nonnegative and strictly increasing")
        if reference is None:
            reference = grid
        elif grid != reference:
            raise ValueError("frequency grids differ between spectra")
        if any(r[2:] != rows[0][2:] for r in rows):
            raise ValueError("block times differ within a spectrum")
    return groups


def integrate(rows, lo, hi):
    if not (math.isfinite(lo) and math.isfinite(hi) and 0 <= lo < hi):
        raise ValueError("band must satisfy 0 <= low < high")
    lo, hi = lo * 2 * math.pi, hi * 2 * math.pi
    if lo < rows[0][0] or hi > rows[-1][0]:
        raise ValueError("band outside spectrum grid")
    def interpolate(x):
        for a, b in zip(rows, rows[1:]):
            if a[0] <= x <= b[0]:
                return a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0])
        raise ValueError("band endpoint outside grid")
    points = [(lo, interpolate(lo))] + [(r[0], r[1]) for r in rows if lo < r[0] < hi] + [(hi, interpolate(hi))]
    return sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(points, points[1:]))



def compact_spectra(args):
    import importlib.util
    from pathlib import Path
    import numpy as np

    spec = importlib.util.spec_from_file_location('nemd_compact', Path(__file__).with_name('nemd_compact.py'))
    compact = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compact)
    data = compact.read(args.input)
    if data['kind'] != args.kind.upper():
        raise ValueError('compact spectrum kind does not match command')
    if not data['complete']:
        raise ValueError('compact spectrum is missing its final record')
    meta = data['metadata']
    low, high = args.band
    if not (math.isfinite(low) and math.isfinite(high) and 0 <= low < high):
        raise ValueError('band must satisfy 0 <= low < high')
    lo, hi = 2*math.pi*low, 2*math.pi*high
    if hi > meta['max_omega'] + 1e-10*max(meta['max_omega'], 1):
        raise ValueError('band outside spectrum grid')
    hi = min(hi, meta['max_omega'])
    if lo >= hi:
        raise ValueError('band outside spectrum grid')
    dt, nc = meta['dt_ps'], meta['Nc']
    lag = np.arange(nc, dtype=float)
    tau = lag*dt
    # Stable analytic integral of cos(omega*tau), including tau=0.
    integral = (hi-lo)*np.cos((hi+lo)*tau/2)*np.sinc((hi-lo)*tau/(2*math.pi))
    if args.kind == 'dos':
        if args.type_id < 0 or not math.isfinite(args.mass_amu) or args.mass_amu <= 0:
            raise ValueError('a single nonnegative type and positive finite mass are required')
        if meta['type_id'] != args.type_id:
            raise ValueError('requested single type absent or compact DOS is mixed-type')
        window = np.ones(1) if nc == 1 else (1+np.cos(math.pi*lag/(nc-1)))/2
        coeff = dt/math.pi*integral*window*np.where(lag == 0, 1., 2.)
        columns = ['record', 'record_block_count', 'record_start_ps', 'record_end_ps', 'bin_id', 'type_id', 'direction', 'low_THz', 'high_THz', 'band_v2_A2_ps2', 'kinetic_equivalent_K']
    else:
        if args.upstream == args.downstream or min(args.upstream,args.downstream) < 0 or max(args.upstream,args.downstream) >= meta['channels']:
            raise ValueError('two distinct valid plane indices are required')
        coeff = np.empty(2*nc-1)
        coeff[0] = dt/math.pi*integral[0]
        coeff[1::2] = dt/math.pi*integral[1:]
        coeff[2::2] = dt/math.pi*integral[1:]
        columns = ['record', 'record_block_count', 'record_start_ps', 'record_end_ps', 'upstream_plane', 'downstream_plane', 'low_THz', 'high_THz', 'upstream_W_m2', 'downstream_W_m2', 'downstream_minus_upstream_W_m2']
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(columns)
    for i, record in enumerate(data['records'][:-1]):
        values = record['correlation'] @ coeff
        prefix = [i, record['count'], record['start_ps'], record['end_ps']]
        if args.kind == 'dos':
            for channel, value in enumerate(values):
                writer.writerow([*prefix, meta['bin_lo'] + channel//3, meta['type_id'], 'xyz'[channel%3], low, high, value, args.mass_amu*AMU*value*1e4/KB])
        else:
            up, down = values[args.upstream], values[args.downstream]
            writer.writerow([*prefix, args.upstream, args.downstream, low, high, up, down, down-up])

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="kind", required=True)
    for kind in ("dos", "shc"):
        p = sub.add_parser(kind)
        p.add_argument("input")
        p.add_argument("--band", nargs=2, type=float, required=True, metavar=("LOW_THZ", "HIGH_THZ"))
        if kind == "dos":
            p.add_argument("--type", type=int, required=True, dest="type_id")
            p.add_argument("--mass-amu", type=float, required=True)
        else:
            p.add_argument("--upstream", type=int, required=True)
            p.add_argument("--downstream", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        with open(args.input, 'rb') as stream:
            is_compact = stream.read(6) == b'NEMD1 '
        if is_compact:
            compact_spectra(args)
            return
        if args.kind == "dos":
            if args.type_id < 0 or not math.isfinite(args.mass_amu) or args.mass_amu <= 0:
                raise ValueError("a single nonnegative type and positive finite mass are required")
            keys = ("block", "bin_id", "type_id", "direction")
            groups = read_spectra(args.input, (*keys, "omega_rad_ps", "vdos_A2_ps", "block_start_ps", "block_end_ps"), keys, "vdos_A2_ps")
            if any(int(k[2]) < 0 for k in groups):
                raise ValueError("mixed-type DOS (type_id -1) cannot be mass weighted")
            selected = [(k, v) for k, v in groups.items() if int(k[2]) == args.type_id]
            if not selected:
                raise ValueError("requested type absent")
            results = []
            for key, rows in sorted(selected):
                v2 = integrate(rows, *args.band) / math.pi
                results.append([*key, *rows[0][2:], *args.band, v2, args.mass_amu * AMU * v2 * 1e4 / KB])
            writer = csv.writer(sys.stdout, lineterminator="\n")
            writer.writerow([*keys, "block_start_ps", "block_end_ps", "low_THz", "high_THz", "band_v2_A2_ps2", "kinetic_equivalent_K"])
            writer.writerows(results)
        else:
            if args.upstream == args.downstream:
                raise ValueError("upstream and downstream planes must differ")
            keys = ("block", "plane_id")
            groups = read_spectra(args.input, (*keys, "omega_rad_ps", "jomega_W_m2_per_rad_ps", "block_start_ps", "block_end_ps"), keys, "jomega_W_m2_per_rad_ps")
            blocks = {key[0] for key in groups if int(key[1]) in (args.upstream, args.downstream)}
            if not blocks:
                raise ValueError("requested planes absent")
            results = []
            for block in sorted(blocks):
                up = groups.get((block, str(args.upstream)))
                down = groups.get((block, str(args.downstream)))
                if up is None or down is None or up[0][2:] != down[0][2:]:
                    raise ValueError("plane pair missing or block times differ")
                results.append([block, *up[0][2:], args.upstream, args.downstream, *args.band, integrate(up, *args.band), integrate(down, *args.band)])
            writer = csv.writer(sys.stdout, lineterminator="\n")
            writer.writerow(["block", "block_start_ps", "block_end_ps", "upstream_plane", "downstream_plane", "low_THz", "high_THz", "upstream_W_m2", "downstream_W_m2", "downstream_minus_upstream_W_m2"])
            for row in results:
                writer.writerow([*row, row[-1] - row[-2]])
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
