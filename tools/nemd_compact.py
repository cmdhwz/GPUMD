#!/usr/bin/env python3
"""Read compact NEMD records and export the final mean spectrum."""
import argparse
from pathlib import Path
import numpy as np


def read(path):
    path = Path(path)
    with path.open('rb') as f:
        try:
            line = f.readline(65537)
            if not line.endswith(b'\n') or len(line) > 65536:
                raise ValueError('missing or oversized header')
            h = line.decode('ascii').split()
            if len(h) < 3 or h[0] != 'NEMD1':
                raise ValueError('invalid magic')
            kind = h[1]
            if kind == 'PROFILE':
                if len(h) != 8:
                    raise ValueError('invalid PROFILE header')
                bins, drift, interval = map(int, h[2:5])
                dt, output = float(h[5]), int(h[6])
                if bins <= 0 or drift not in (0, 1) or interval <= 0 or not np.isfinite(dt) or dt <= 0 or output <= 0:
                    raise ValueError('invalid PROFILE dimensions')
                if '/' in h[7] or '\\' in h[7] or h[7] in ('.', '..') or ':' in h[7]:
                    raise ValueError('geometry prefix must be a filename')
                meta = dict(bins=bins, remove_drift=drift, sample_interval=interval, dt_fs=dt, output_interval_samples=output, geom_prefix=h[7])
                free = _array(f, '<i4', bins)
                if np.any(free < 0):
                    raise ValueError('negative free atom count')
                records = []
                while True:
                    raw = f.read(48)
                    if not raw:
                        break
                    if len(raw) != 48:
                        raise ValueError('truncated PROFILE record')
                    step, start, end, samples, source, sink = np.frombuffer(raw, '<f8')
                    temp = _array(f, '<f4', bins)
                    if (not np.isfinite([step, start, end, samples]).all() or step < 0 or step != int(step) or samples <= 0 or samples != int(samples) or samples > output or start > end or not _bath(source, sink) or np.any(np.isinf(temp)) or np.any(temp[np.isfinite(temp)] < 0)):
                        raise ValueError('invalid PROFILE record')
                    if records and end <= records[-1]['end_ps']:
                        raise ValueError('PROFILE times must increase')
                    records.append(dict(step=int(step), block_start_ps=start, end_ps=end, sample_count=int(samples), bath_source_eV=source, bath_sink_eV=sink, temperature_K=temp))
                return dict(kind=kind, metadata=meta, free_counts=free, records=records)
            if kind not in ('DOS', 'SHC') or (kind == 'DOS' and len(h) != 11) or (kind == 'SHC' and len(h) < 10):
                raise ValueError('invalid spectrum header')
            channels, nc, block_samples = map(int, h[2:5])
            dt, nw, maximum = float(h[5]), int(h[6]), float(h[7])
            if channels <= 0 or nc <= 0 or block_samples <= 0 or nw < 2 or not np.isfinite([dt, maximum]).all() or dt <= 0 or maximum <= 0:
                raise ValueError('invalid spectrum dimensions')
            meta = dict(channels=channels, Nc=nc, block_samples=block_samples, dt_ps=dt, num_omega=nw, max_omega=maximum)
            if kind == 'DOS':
                lo, hi, type_id = map(int, h[8:11])
                if lo < 0 or hi <= lo or channels != 3 * (hi - lo) or type_id < -1:
                    raise ValueError('invalid DOS bins')
                meta.update(bin_lo=lo, bin_hi=hi, type_id=type_id)
            else:
                area = float(h[8]); planes = np.asarray([float(x) for x in h[9:]])
                if len(planes) != channels or not np.isfinite(planes).all() or not np.isfinite(area) or area <= 0:
                    raise ValueError('invalid SHC planes')
                meta.update(area_A2=area, plane_A=planes)
            records = []
            complete = False
            while True:
                raw = f.read(40)
                if not raw:
                    break
                if len(raw) != 40:
                    raise ValueError('truncated spectrum record')
                count, start, end, source, sink = np.frombuffer(raw, '<f8')
                if complete or not np.isfinite(count) or count < 0 or count != int(count):
                    raise ValueError('invalid spectrum record count or trailing record')
                item = dict(count=int(count), start_ps=start, end_ps=end, bath_source_eV=source, bath_sink_eV=sink)
                if count == 0:
                    if not records:
                        raise ValueError('final spectrum without complete blocks')
                    item['spectrum'] = _array(f, '<f4' if kind == 'DOS' else '<f8', channels * nw).reshape(channels, nw)
                    complete = True
                else:
                    if (not np.isfinite([start, end]).all() or end < start or not _bath(source, sink) or
                            (records and start < records[-1]['end_ps'])):
                        raise ValueError('invalid spectrum record metadata')
                    if kind == 'DOS':
                        c0 = _array(f, '<f8', channels)
                        tail = _array(f, '<f4', channels * (nc - 1)).reshape(channels, nc - 1).astype(float)
                        item['correlation'] = np.column_stack((c0, tail * np.where(c0 == 0, 1, c0)[:, None]))
                    else:
                        item['correlation'] = _array(f, '<f8', channels * (2 * nc - 1)).reshape(channels, 2 * nc - 1)
                payload = item['spectrum' if count == 0 else 'correlation']
                if kind == 'DOS':
                    valid_rows = np.isfinite(payload).all(axis=1) | np.isnan(payload).all(axis=1)
                    if not valid_rows.all():
                        raise ValueError('invalid DOS payload')
                elif not np.isfinite(payload).all():
                    raise ValueError('non-finite spectrum payload')
                records.append(item)
            if complete:
                meta['frequency_rad_ps'] = np.linspace(0, maximum, nw)
            return dict(kind=kind, metadata=meta, records=records, complete=complete, total_blocks=sum(r['count'] for r in records))
        except (ValueError, UnicodeError, OverflowError) as error:
            raise ValueError(f'{path}: {error}') from error


def _array(f, dtype, count):
    size = np.dtype(dtype).itemsize * count
    position = f.tell()
    f.seek(0, 2)
    remaining = f.tell() - position
    f.seek(position)
    if size > remaining:
        raise ValueError('truncated payload')
    data = f.read(size)
    if len(data) != size:
        raise ValueError('truncated payload')
    return np.frombuffer(data, dtype=dtype).copy()


def _bath(source, sink):
    return (np.isfinite(source) and np.isfinite(sink)) or (np.isnan(source) and np.isnan(sink))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path, help='new text table; existing files are never overwritten')
    args = parser.parse_args()
    data = read(args.input)
    if data['kind'] == 'PROFILE' or not data['complete']:
        parser.error('input has no final DOS or SHC spectrum')
    meta = data['metadata']
    spectrum = data['records'][-1]['spectrum']
    with args.output.open('x', encoding='utf-8') as out:
        out.write('# omega_rad_ps ' + ' '.join(
            (f'bin{meta["bin_lo"] + i // 3}_{"xyz"[i % 3]}' if data['kind'] == 'DOS' else f'plane{i}_A{meta["plane_A"][i]:g}')
            for i in range(meta['channels'])) + '\n')
        np.savetxt(out, np.column_stack((meta['frequency_rad_ps'], spectrum.T)))


if __name__ == '__main__':
    main()
