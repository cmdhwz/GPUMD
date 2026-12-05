"""Independent small-system oracle for periodic-image DP graphs.

Positions and lattice vectors are Cartesian. The finite image range supplied by
the caller must enclose all images within the cutoff; this deliberately does not
use the GPU builder's reciprocal-space bounds or linked cells.
"""
from itertools import product


def edges(positions, types, lattice, pbc, cutoff, keep=None, image_limit=4):
    result = []
    shifts = [range(-image_limit, image_limit + 1) if periodic else (0,)
              for periodic in pbc]
    for i, center in enumerate(positions):
        for j, neighbor in enumerate(positions):
            if keep is not None and not keep[types[i]][types[j]]:
                continue
            for shift in product(*shifts):
                if i == j and shift == (0, 0, 0):
                    continue
                vector = tuple(neighbor[d] - center[d] + sum(
                    shift[k] * lattice[k][d] for k in range(3)) for d in range(3))
                if sum(x * x for x in vector) < cutoff * cutoff:
                    result.append((i, j, shift, vector))
    return result


def self_check():
    one = edges([(0, 0, 0)], [0], [(1, 0, 0), (0, 5, 0), (0, 0, 5)],
                (True, True, True), 1.1)
    assert {edge[2] for edge in one} == {(-1, 0, 0), (1, 0, 0)}
    assert not edges([(0, 0, 0)], [0], [(1, 0, 0), (0, 5, 0), (0, 0, 5)],
                     (False, True, True), 1.1)
    slab = edges([(0, 0, 0), (0.2, 0, 0)], [0, 1],
                 [(1, 0, 0), (0, 5, 0), (0, 0, 5)], (True, True, False),
                 1.1, [[1, 0], [0, 1]])
    assert len(slab) == 4 and all(i == j for i, j, _, _ in slab)
    skew = [(2, 0, 0), (1.9, 0.2, 0), (0, 0, 4)]
    skew_edges = edges([(0, 0, 0)], [0], skew, (True, True, False), 0.5)
    assert {e[2] for e in skew_edges} == {(-2, 2, 0), (-1, 1, 0), (1, -1, 0), (2, -2, 0)}
    assert skew_edges == edges([(0, 0, 0)], [0], skew, (True, True, False), 0.5, image_limit=8)
    # Two independent frames: CSR indexes only physical edges, and the
    # source-order permutation indexes the destination-major edge array.
    frame0 = edges([(0, 0, 0), (0.2, 0, 0)], [0, 1], skew,
                   (True, True, False), 0.5)
    frame1 = edges([(0, 0, 0), (0.3, 0, 0)], [0, 1], skew,
                   (True, True, False), 0.5)
    pairs = [(i + 2 * frame, j + 2 * frame)
             for frame, frame_edges in enumerate((frame0, frame1))
             for i, j, _, _ in frame_edges]
    assert all(dst // 2 == src // 2 for dst, src in pairs)
    order = sorted(range(len(pairs)), key=lambda e: pairs[e][1])
    assert sorted(order) == list(range(len(pairs)))
    assert [pairs[e][1] for e in order] == sorted(src for _, src in pairs)
    for node in range(4):
        assert sum(dst == node for dst, _ in pairs) == sum(src == node for _, src in pairs)
    print("independent periodic-image reference self-check: PASS")


if __name__ == "__main__":
    self_check()
