"""Zero-padding the polynomial basis must leave the potential unchanged."""
import subprocess

import numpy as np
import pytest


@pytest.mark.parametrize("model,nr,na,side,extra", [
    ("nep4", 6, 6, 20, 0), ("nep4", 7, 5, 20, 0),
    ("nep4_charge2", 8, 8, 20, 0), ("nep4_charge2", 6, 6, 20, 0),
    ("nep4_charge2", 7, 5, 20, 0), ("nep4_charge2", 8, 8, 9, 0),
    ("nep4_charge1", 7, 5, 9, 1), ("nep4_charge1", 7, 5, 20, 1),
])
def test_basis_padding(tmp_path, gpumd_command, model, nr, na, side, extra):
    rng = np.random.default_rng(712)
    dim = nr + 1 + (5 + extra) * (na + 1)
    charge = "charge" in model
    weights = rng.normal(0, 0.1, (dim + 2 + charge) * 12 + 1 + charge)
    if charge:
        weights[-1] = 1
    radial = rng.normal(0, 0.2, (nr + 1, 6))
    angular = rng.normal(0, 0.2, (na + 1, 4))
    positions = rng.uniform(0, 6, (41, 3))

    def evaluate(r, a):
        path = tmp_path / f"{r}_{a}"
        path.mkdir()
        with (path / "model.xyz").open("w") as f:
            print(len(positions), file=f)
            print(f'Lattice="{side} 0 0 0 {side} 0 0 0 {side}" Properties=species:S:1:pos:R:3 pbc="T T T"', file=f)
            np.savetxt(f, positions, fmt="C %.14g %.14g %.14g")
        with (path / "nep.txt").open("w") as f:
            print(f"{model} 1 C\ncutoff 5 4 64 64\nn_max {nr} {na}\nbasis_size {r} {a}", file=f)
            print(f"l_max 4 2 {extra}\nANN 12 0", file=f)
            np.savetxt(f, weights)
            for c, degree in ((radial, r), (angular, a)):
                np.savetxt(f, np.pad(c, ((0, 0), (0, degree + 1 - c.shape[1]))).ravel())
            np.savetxt(f, np.ones(dim))
        (path / "run.in").write_text(
            "potential nep.txt\n" + ("kspace pppm 0.8\n" if charge else "") +
            "velocity 100 seed 12\ntime_step 0.01\nensemble nve\n"
            "dump_xyz 1 frame.xyz force potential virial\nrun 1\n")
        subprocess.run([gpumd_command], cwd=path, check=True, timeout=60)
        data = np.loadtxt(path / "frame.xyz", skiprows=2, usecols=range(4, 17))
        assert data.shape == (len(positions), 13) and np.isfinite(data).all()
        return data

    expected = evaluate(8, 8)
    assert np.linalg.norm(expected[:, :3]) > 1e-5
    for r, a in [(5, 3), (8, 10), (16, 12)]:
        np.testing.assert_allclose(evaluate(r, a), expected, atol=2e-6, rtol=1e-4)
