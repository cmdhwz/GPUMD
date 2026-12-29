#!/usr/bin/env python3
"""Validate detailed proton records, or replay them with a different dwell time."""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sections(path, detail=False):
    result = []
    current = None
    with path.open('rb') as stream:
        while True:
            offset = stream.tell()
            raw = stream.readline()
            if not raw:
                break
            line = raw.decode('utf-8').strip()
            if line.startswith('# new segment:'):
                require(current is None or not detail or current.get('end') is not None,
                        f'{path}: interrupted segment')
                current = {'offset': offset, 'rows': [], 'end': None}
                if detail:
                    current['meta'] = dict(field.split('=', 1) for field in line.split()[3:])
                result.append(current)
            elif line.startswith('# end segment:'):
                require(current is not None and current['end'] is None, f'{path}: unexpected end')
                current['end'] = dict(field.split('=', 1) for field in line.split()[3:])
            elif line and not line.startswith('#'):
                require(current is not None and current['end'] is None, f'{path}: unexpected row')
                current['rows'].append(line.split())
    if detail:
        require(all(s['end'] is not None for s in result), f'{path}: incomplete segment')
        for s in result:
            require(int(s['end']['rows']) == len(s['rows']), f'{path}: row count mismatch')
    return result


def replay(segment, dwell):
    meta = segment['meta']
    dt, interval = float(meta['dt_fs']), int(meta['interval_steps'])
    last = int(segment['end']['last_sample_step'])
    require(math.isfinite(dt) and dt > 0 and interval > 0 and last >= 0 and last % interval == 0,
            'invalid sampling grid')
    steps = max(0, math.ceil(dwell / (dt * interval) - 1e-9)) * interval
    per_h = defaultdict(list)
    for row in segment['rows']:
        require(len(row) == 4, 'invalid segment row')
        h, candidate, first, end = map(int, row)
        require(h > 0 and candidate >= 0 and first >= 0 and first <= end <= last and
                first % interval == 0 and end % interval == 0, 'invalid candidate segment')
        per_h[h].append((first, end, candidate))
    require(per_h, 'segment contains no hydrogen')
    initial, events = {}, []
    for h, parts in per_h.items():
        parts.sort()
        cursor, previous, confirmed = 0, None, 0
        for first, end, candidate in parts:
            require(first == cursor and candidate != previous, f'H {h}: gap, overlap or unmerged segments')
            cursor, previous = end + interval, candidate
            confirm = first + steps
            if candidate and confirm <= end and candidate != confirmed:
                if confirmed:
                    events.append((first, confirm, h, confirmed, candidate))
                else:
                    initial[h] = (h, candidate, first, confirm)
                confirmed = candidate
        require(cursor == last + interval, f'H {h}: incomplete coverage')
        initial.setdefault(h, (h, 0, -1, -1))
    return dt, initial, sorted(events, key=lambda e: e[1])


def verify(path, override=None):
    require(path.name.startswith('proton_segments') and path.name.endswith('.out'), 'expected proton_segments*.out')
    suffix = path.name[len('proton_segments'):]
    sibling = lambda kind: path.with_name('proton_' + kind + suffix)
    segments = sections(path, True)
    initials = sections(sibling('initial'), True)
    events = sections(sibling('events'))
    summaries = sections(sibling('hopping'))
    if sibling('geometry').exists():
        for geometry in sections(sibling('geometry'), True):
            require(any(geometry['meta'] == s['meta'] and geometry['end']['last_sample_step'] == s['end']['last_sample_step'] for s in segments), 'geometry segment identity mismatch')
    require(segments and len(events) == len(summaries), 'missing or mismatched segments')
    by_id = {s['offset']: (i, s) for i, s in enumerate(events)}
    require(len(segments) == len(initials), 'initial and segment count mismatch')
    ids = set()
    previous_id = -1
    for s, init in zip(segments, initials):
        m = s['meta']
        sid = int(m['segment_id'])
        require(sid > previous_id and sid not in ids and sid in by_id and init['meta'] == m and init['end']['last_sample_step'] == s['end']['last_sample_step'], 'detail segment identity mismatch')
        previous_id = sid
        ids.add(sid)
        require(m['schema'] == '1', 'unsupported schema')
        dwell = float(m['dwell_fs'])
        require(math.isfinite(dwell) and dwell >= 0, 'invalid dwell')
        dt, initial, predicted = replay(s, dwell)
        require(int(m['dwell_steps']) == max(0, math.ceil(dwell / (dt * int(m['interval_steps'])) - 1e-9)) * int(m['interval_steps']), 'dwell steps mismatch')
        initial_rows = [tuple(map(int, row)) for row in init['rows']]
        require(len(initial_rows) == len(initial) and set(initial_rows) == set(initial.values()), 'initial mismatch')
        index, event_section = by_id[sid]
        actual = []
        for row in event_section['rows']:
            require(len(row) == 5, 'invalid event row')
            onset, confirm = (float(row[i]) for i in (0, 1))
            require(math.isfinite(onset) and math.isfinite(confirm), 'invalid event time')
            actual.append((onset, confirm, *map(int, row[2:])))
        formatted = [(float(f'{first * dt / 1000:.10g}'), float(f'{confirm * dt / 1000:.10g}'), h, old, new)
                     for first, confirm, h, old, new in predicted]
        require([e[1] for e in actual] == sorted(e[1] for e in actual) and Counter(actual) == Counter(formatted), 'event mismatch')
        previous_time = -1.0
        event_index = 0
        active_h = set()
        for row in summaries[index]['rows']:
            require(len(row) == 4, 'invalid summary row')
            time, count, distinct, rate = map(float, row)
            require(math.isfinite(time) and time > previous_time and time <= float(f"{int(s['end']['last_sample_step']) * dt / 1000:.10g}"), 'invalid summary time')
            previous_time = time
            sample_step = round(time * 1000 / (dt * int(m['interval_steps']))) * int(m['interval_steps'])
            require(float(f'{sample_step * dt / 1000:.10g}') == time, 'summary off sampling grid')
            while event_index < len(predicted) and predicted[event_index][1] <= sample_step:
                active_h.add(predicted[event_index][2])
                event_index += 1
            expected_rate = event_index / (len(initial) * (sample_step * dt / 1000)) if time else 0
            require(count == event_index and distinct == len(active_h) and math.isclose(rate, expected_rate, rel_tol=1e-8, abs_tol=1e-10), 'summary mismatch')
        require(summaries[index]['rows'], 'missing summary rows')
        require(previous_time == float(f"{int(s['end']['last_sample_step']) * dt / 1000:.10g}"), 'incomplete summary')
        if override is not None:
            _, _, other = replay(s, override)
            print(f'# segment_id={sid} dwell_fs={override:g} columns onset_ps confirm_ps H_ID from_O to_O')
            for first, confirm, h, old, new in other:
                print(f'{first * dt / 1000:.10g} {confirm * dt / 1000:.10g} {h} {old} {new}')
    return len(segments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('segments', type=Path)
    parser.add_argument('--dwell-fs', type=float)
    args = parser.parse_args()
    if args.dwell_fs is not None and (not math.isfinite(args.dwell_fs) or args.dwell_fs < 0):
        parser.error('--dwell-fs must be finite and nonnegative')
    try:
        count = verify(args.segments, args.dwell_fs)
    except (ValueError, KeyError, OSError, UnicodeError, OverflowError) as exc:
        print(f'proton replay: {exc}', file=sys.stderr)
        return 1
    print(f'Validated {count} detailed segment(s).', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
