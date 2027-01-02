"""Generate separate equilibration and production inputs for the AlAs/GaAs study."""
import argparse
import json
import math
import re
import shutil
from pathlib import Path


def reference(model, potential):
    with Path(model).open(encoding='utf-8') as source:
        count = int(source.readline())
        header = source.readline()
        if count != 6*6*40*8 or 'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:3' not in header:
            raise ValueError('reference must be the 6x6x40 model with expected species, position, mass, velocity and groups')
        match = re.search(r'Lattice="([^"]+)"', header)
        lattice = [float(x) for x in match.group(1).split()] if match else []
        if len(lattice) != 9 or any(lattice[i] != 0 for i in (1, 2, 3, 5, 6, 7)):
            raise ValueError('reference must have an orthogonal lattice')
        masses = {}
        for _ in range(count):
            row = source.readline().split()
            if len(row) < 5 or row[0] not in ('Al', 'Ga', 'As'):
                raise ValueError('invalid reference species or mass')
            mass = float(row[4])
            if not math.isfinite(mass) or mass <= 0 or (row[0] in masses and masses[row[0]] != mass):
                raise ValueError('invalid or inconsistent reference mass')
            masses[row[0]] = mass
    if (set(masses) != {'Al', 'Ga', 'As'} or
            not all(math.isfinite(lattice[i]) and lattice[i] > 0 for i in (0, 4, 8))):
        raise ValueError('reference needs all three species and positive lattice lengths')
    if Path(potential).read_text(encoding='utf-8').splitlines()[0].split() != ['nep4', '3', 'Al', 'Ga', 'As']:
        raise ValueError('potential must be nep4 3 Al Ga As in this order')
    return lattice[0]/6, lattice[4]/6, lattice[8]/40, masses


def bin_width_for(az):
    width = math.nextafter(az, math.inf)
    if any(math.ceil((n*az)/width) != n for n in (83, 160)):
        raise ValueError('cannot represent requested bin count with one-ULP width adjustment')
    return width


def input_texts(system, bias, az, width, seed, warm_steps, production_steps):
    ncell = 160 if system == 'hetero' else 83
    interface = f'interfaces 1 {80*width:.17g}' if system == 'hetero' else 'interfaces 0'
    positions = ([10, 30, 50, 70, 80, 90, 110, 130, 150] if system == 'hetero'
                 else [10, 20, 30, 41, 53, 63, 73])
    planes = ' '.join(f'{x*width:.17g}' for x in positions)
    geometry = (f'axis z\nbin_width_A {width:.17g}\n{interface}\n'
                f'sampling_planes {len(positions)} {planes}\nmaterial_group 2\nbath_groups 0 1 2\n')
    warm = (f'potential nep.txt\ntime_step 1\nvelocity 300 seed {seed}\nfix 3\n'
            f'ensemble heat_lan 300 200 {bias} 1 2\ndump_restart 1000\nrun {warm_steps}\n')
    # Mainline compacts the potential to active species in the original order.
    left_type, right_type, as_type = (0, 1, 2) if system == 'hetero' else (0, 0, 1)
    split = 80 if system == 'hetero' else ncell//2
    production = (f'potential nep.txt\ntime_step 1\nfix 3\n'
        f'ensemble heat_lan 300 200 {bias} 1 2\ndump_restart 10000\n'
        'interface_geometry geometry.in geom\ncompute_interface_profile 20 50 yes profile.out\n'
        f'compute_interface_dos 20 100 250 201 157.079632679 3 {split} {left_type} catL\n'
        f'compute_interface_dos 20 100 250 201 157.079632679 {split} {ncell-3} {right_type} catR\n'
        f'compute_interface_dos 20 100 250 201 157.079632679 3 {ncell-3} {as_type} arsenic\n'
        f'compute_interface_shc 20 100 250 201 157.079632679 2.0 flux\nrun {production_steps}\n')
    return warm, geometry, production


def atoms(system, ax, ay, az, masses):
    ncell = 160 if system == 'hetero' else 83
    base = ((0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0))
    for cell in range(ncell):
        material = 0 if system == 'AlAs' or (system == 'hetero' and cell < 80) else 1
        cation = 'Al' if material == 0 else 'Ga'
        bath = 3 if cell in (0, ncell-1) else 1 if cell in (1, 2) else 2 if cell in (ncell-3, ncell-2) else 0
        for ix in range(6):
            for iy in range(6):
                for species, offset in ((cation, 0.), ('As', .25)):
                    for x, y, z in base:
                        yield (species, (ix+x+offset)*ax, (iy+y+offset)*ay,
                               (cell+z+offset+.125)*az, masses[species], bath, cell, material)


def generate(output, model, potential, al_mass=None, warm_steps=1000000, production_steps=5000000):
    ax, ay, az, masses = reference(model, potential)
    bin_width = bin_width_for(az)
    if al_mass is not None:
        if not math.isfinite(al_mass) or al_mass <= 0:
            raise ValueError('Al mass must be finite and positive')
        masses['Al'] = al_mass
    if warm_steps < 1 or production_steps < 5000 or warm_steps % 1000 or production_steps % 5000:
        raise ValueError('warm steps must be a positive multiple of 1000 and production steps a positive multiple of 5000')
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    manifest = {'ax_A': ax, 'ay_A': ay, 'az_A': az, 'masses_amu': masses,
                'hetero_cells': 160, 'pure_cells': 83, 'active_cells_per_side': 77,
                'warm_steps': warm_steps, 'production_steps': production_steps, 'cases': []}
    for system in ('hetero', 'AlAs', 'GaAs'):
        ncell = 160 if system == 'hetero' else 83
        for bias, name in ((10, 'plus10'), (-10, 'minus10'), (0, 'zero')):
            case = root / system / name
            warm, prod = case / 'warm', case / 'production'
            warm.mkdir(parents=True)
            prod.mkdir()
            for dest in (warm, prod):
                shutil.copyfile(potential, dest / 'nep.txt')
            with (warm / 'model.xyz').open('x', encoding='utf-8') as out:
                out.write(f'{ncell*6*6*8}\n')
                out.write(f'pbc="T T F" Lattice="{6*ax:.17g} 0 0 0 {6*ay:.17g} 0 0 0 {ncell*az:.17g}" '
                          'Properties=species:S:1:pos:R:3:mass:R:1:group:I:3\n')
                for species, x, y, z, mass, bath, bin_id, material in atoms(system, ax, ay, az, masses):
                    out.write(f'{species} {x:.17g} {y:.17g} {z:.17g} {mass:.17g} {bath} {bin_id} {material}\n')
            seed = 12000 + len(manifest['cases'])
            warm_input, geometry, prod_input = input_texts(system, bias, az, bin_width, seed, warm_steps, production_steps)
            (warm / 'run.in').write_text(warm_input, encoding='utf-8')
            (prod / 'geometry.in').write_text(geometry, encoding='utf-8')
            (prod / 'run.in').write_text(prod_input, encoding='utf-8')
            manifest['cases'].append({'system': system, 'bias_K': bias, 'seed': seed,
                                      'warm': str(warm.relative_to(root)), 'production': str(prod.relative_to(root))})
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output'); parser.add_argument('model'); parser.add_argument('potential')
    parser.add_argument('--al-mass', type=float)
    parser.add_argument('--warm-steps', type=int, default=1000000)
    parser.add_argument('--production-steps', type=int, default=5000000)
    args = parser.parse_args()
    generate(args.output, args.model, args.potential, args.al_mass, args.warm_steps, args.production_steps)


if __name__ == '__main__':
    main()
