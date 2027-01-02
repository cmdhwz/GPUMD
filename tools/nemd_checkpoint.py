#!/usr/bin/env python3
"""Restore a compact NEMD checkpoint using its original model.xyz template."""
import argparse
import math
from pathlib import Path
import shlex
import struct


def read(path):
    data = Path(path).read_bytes()
    if len(data) < 136 or data[:8] != b'NEMDCP1\0':
        raise ValueError('invalid or truncated checkpoint header')
    checksum = 14695981039346656037
    for byte in data[:-8]:
        checksum = ((checksum ^ byte) * 1099511628211) & ((1 << 64) - 1)
    if checksum != struct.unpack_from('<Q', data, len(data) - 8)[0]:
        raise ValueError('checkpoint checksum mismatch')
    offset = 8
    def take(fmt):
        nonlocal offset
        size = struct.calcsize(fmt)
        if offset + size > len(data) - 8:
            raise ValueError('truncated checkpoint')
        result = struct.unpack_from(fmt, data, offset)
        offset += size
        return result
    step, count = take('<qq')
    pbc = take('<3i')
    box = take('<9d')
    energy = take('<2d')
    if (step <= 0 or count <= 0 or count > (len(data) - offset) // 13 or
            any(x not in (0, 1) for x in pbc) or not all(map(math.isfinite, box + energy))):
        raise ValueError('invalid checkpoint metadata')
    symbols, masses = [], []
    for _ in range(count):
        length, = take('<I')
        if not 1 <= length <= 16 or offset + length > len(data) - 8:
            raise ValueError('invalid atom symbol')
        try:
            symbol = data[offset:offset + length].decode('ascii')
        except UnicodeError as error:
            raise ValueError('invalid atom symbol') from error
        offset += length
        mass, = take('<d')
        if not symbol.isalpha() or not math.isfinite(mass) or mass <= 0:
            raise ValueError('invalid atom metadata')
        symbols.append(symbol); masses.append(mass)
    group_count, = take('<I')
    if group_count > (len(data) - 8 - offset) // (4 * count):
        raise ValueError('invalid group count')
    groups = [take(f'<{count}i') for _ in range(group_count)]
    if any(label < 0 or label >= count for group in groups for label in group):
        raise ValueError('invalid group label')
    position = take(f'<{3 * count}d')
    velocity = take(f'<{3 * count}d')
    if offset != len(data) - 8 or not all(map(math.isfinite, position + velocity)):
        raise ValueError('invalid checkpoint payload')
    return dict(step=step, count=count, pbc=pbc, box=box, energy=energy,
                symbols=symbols, masses=masses, groups=groups, position=position, velocity=velocity)


def restore(checkpoint, template, output):
    state = read(checkpoint)
    lines = Path(template).read_text(encoding='utf-8').splitlines()
    n = state['count']
    if len(lines) != n + 2 or int(lines[0].strip()) != n:
        raise ValueError('template atom count or frame count differs')
    header = dict(token.split('=', 1) for token in shlex.split(lines[1]) if '=' in token)
    header = {key.lower(): value for key, value in header.items()}
    lattice = tuple(map(float, header['lattice'].split()))
    pbc = tuple({'T': 1, 'F': 0}[x.upper()] for x in header.get('pbc', 'T T T').split())
    box = state['box']
    expected_lattice = tuple(box[i] for i in (0, 3, 6, 1, 4, 7, 2, 5, 8))
    if len(lattice) != 9 or pbc != state['pbc'] or not all(
            math.isfinite(a) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
            for a, b in zip(lattice, expected_lattice)):
        raise ValueError('template box or PBC differs')
    spec = header['properties'].split(':')
    if len(spec) % 3:
        raise ValueError('invalid template properties')
    fields, offset = {}, 0
    for i in range(0, len(spec), 3):
        name, kind, width = spec[i:i + 3]; name = name.lower(); width = int(width)
        if name in fields or kind.upper() not in ('S', 'R', 'I') or width <= 0:
            raise ValueError('invalid template properties')
        fields[name] = (offset, width, kind.upper()); offset += width
    for name, width, kind in (('species', 1, 'S'), ('pos', 3, 'R')):
        if name not in fields or fields[name][1:] != (width, kind):
            raise ValueError('template requires species and position')
    if 'mass' in fields and fields['mass'][1:] != (1, 'R'):
        raise ValueError('invalid mass property')
    if 'vel' in fields and fields['vel'][1:] != (3, 'R'):
        raise ValueError('invalid velocity property')
    group_count = len(state['groups'])
    if (fields.get('group', (0, 0, 'I'))[1:] != (group_count, 'I')):
        raise ValueError('template group methods differ')
    output_rows = []
    for i, line in enumerate(lines[2:]):
        row = line.split()
        if len(row) != offset or row[fields['species'][0]] != state['symbols'][i]:
            raise ValueError('template atom identity or column count differs')
        if 'mass' in fields:
            mass = float(row[fields['mass'][0]])
            if not math.isfinite(mass) or not math.isclose(mass, state['masses'][i], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError('template atom mass differs')
        labels = [int(row[fields['group'][0] + g]) for g in range(group_count)]
        if labels != [state['groups'][g][i] for g in range(group_count)]:
            raise ValueError('template group labels differ')
        for name in ('pos', 'vel'):
            if name in fields and not all(math.isfinite(float(x)) for x in row[fields[name][0]:fields[name][0] + 3]):
                raise ValueError('invalid template coordinates or velocity')
        values = [state['position'][d * n + i] for d in range(3)] + [state['masses'][i]] + [state['velocity'][d * n + i] for d in range(3)]
        output_rows.append(state['symbols'][i] + ' ' + ' '.join(format(x, '.17g') for x in values) + ''.join(f' {g}' for g in labels))
    lattice_text = ' '.join(format(x, '.17g') for x in expected_lattice)
    pbc_text = ' '.join('T' if x else 'F' for x in pbc)
    props = 'species:S:1:pos:R:3:mass:R:1:vel:R:3'
    if group_count:
        props += f':group:I:{group_count}'
    text = f'{n}\npbc="{pbc_text}" Lattice="{lattice_text}" Properties={props}\n' + '\n'.join(output_rows) + '\n'
    with Path(output).open('x', encoding='utf-8', newline='\n') as f:
        f.write(text)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slot'); parser.add_argument('template'); parser.add_argument('output')
    args = parser.parse_args()
    try:
        state = restore(args.slot, args.template, args.output)
    except (OSError, ValueError, KeyError, struct.error) as error:
        parser.exit(1, f'checkpoint restore failed: {error}\n')
    print(f"step {state['step']}; bath source/sink eV {state['energy'][0]:.17g} {state['energy'][1]:.17g}")
    print('Restored coordinates and velocities start a new segment; RNG state is not resumed.')


if __name__ == '__main__':
    main()
