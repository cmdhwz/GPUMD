"""Check total-virial and per-atom stress formulas independently on the CPU."""
import math
import random


def check(n, beads):
    rng = random.Random(42 + n + beads)
    volume, temperature = 123.0, 0.017
    # GPUMD component order and the DeePMD row-major total mapping.
    mapping = (0, 4, 8, 3, 6, 7)
    atomic = [[[rng.uniform(-1, 1) for _ in range(9)] for _ in range(n)]
              for _ in range(beads)]
    total = [[sum(atom[k] for atom in frame) for k in range(9)] for frame in atomic]
    velocities = [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(n)]
    masses = [rng.uniform(1, 3) for _ in range(n)]
    products = ((0, 0), (1, 1), (2, 2), (1, 0), (2, 0), (2, 1))
    for d, (x, y) in enumerate(products):
        kinetic = sum(m * v[x] * v[y] for m, v in zip(masses, velocities))
        old = (kinetic + sum(atom[mapping[d]] for atom in atomic[0])) / volume
        new = (kinetic + total[0][mapping[d]]) / volume
        assert math.isclose(old, new, rel_tol=1e-12, abs_tol=1e-12)

    positions = [[[rng.uniform(-1, 1) for _ in range(3)] for _ in range(n)]
                 for _ in range(beads)]
    forces = [[[rng.uniform(-1, 1) for _ in range(3)] for _ in range(n)]
              for _ in range(beads)]
    center = [[sum(positions[b][i][d] for b in range(beads)) / beads
               for d in range(3)] for i in range(n)]
    products = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    for d, (x, y) in enumerate(products):
        correction = sum(-(positions[b][i][x] - center[i][x]) * forces[b][i][y]
                         for b in range(beads) for i in range(n)) / beads
        old = sum(atomic[b][i][mapping[d]] for b in range(beads) for i in range(n)) / beads
        new = sum(frame[mapping[d]] for frame in total) / beads
        ideal = n * temperature if d < 3 else 0.0
        assert math.isclose((ideal + correction + old) / volume,
                            (ideal + correction + new) / volume,
                            rel_tol=1e-12, abs_tol=1e-12)


if __name__ == "__main__":
    for atoms in (1, 37, 4095, 4096):
        for beads in (1, 4):
            check(atoms, beads)
    print("total-virial CPU formulas: PASS")
