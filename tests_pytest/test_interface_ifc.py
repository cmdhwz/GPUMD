import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from interface_ifc import load_ifcs, process, sparse_force


def fixture(tmp_path):
    path = tmp_path / "ifc.npz"
    np.savez(path, indices3=np.array([[0, 0, 1], [1, 1, 1]]), values3=[6., 12.],
             indices4=np.array([[0, 0, 1, 1], [0, 0, 0, 0]]), values4=[20., 24.])
    return path


def test_force_and_projection(tmp_path):
    # The on-disk table must be lexicographically sorted.
    path = tmp_path / "ifc.npz"
    np.savez(path, indices3=[[0, 0, 1], [1, 1, 1]], values3=[6., 12.],
             indices4=[[0, 0, 0, 0], [0, 0, 1, 1]], values4=[24., 20.])
    tables = load_ifcs(path, 3)
    x = np.array([[2., 3., 0.], [-1., 2., 0.]])
    f3 = sparse_force(x, tables[3], 1)
    f4 = sparse_force(x, tables[4], 1)
    np.testing.assert_allclose(f3, np.column_stack((-6*x[:, 0]*x[:, 1],
        -3*x[:, 0]**2-6*x[:, 1]**2, np.zeros(len(x)))))
    np.testing.assert_allclose(f4, np.column_stack((-4*x[:, 0]**3-10*x[:, 0]*x[:, 1]**2,
        -10*x[:, 0]**2*x[:, 1], np.zeros(len(x)))))
    ref = tmp_path / "ref.npz"
    np.savez(ref, atom_id=[0], mass_amu=[4.], equilibrium_A=[[0., 0., 0.]],
             eigenvectors=np.eye(3), omega_rad_ps=[0., 0., 0.])
    dump = tmp_path / "dump"
    row = np.zeros(17); row[:4] = [0, 1, .1, 0]; row[7:10] = x[0]; row[10:13] = [1., 2., 3.]
    row[13:16] = f3[0] + 0.5*f4[0]
    np.savetxt(dump, [row])
    output = tmp_path / "out"
    process(dump, ref, path, output, lambda4=.5, chunk=1)
    result = np.loadtxt(output)
    np.testing.assert_allclose(result[:3, 4], row[10:13]*f3[0])
    np.testing.assert_allclose(result[:3, 5], row[10:13]*f4[0]*.5)
    np.testing.assert_allclose(result[:, 7], 0, atol=1e-12)
    np.testing.assert_allclose(result[-1, 4:7], result[:3, 4:7].sum(axis=0))
    with pytest.raises(ValueError):
        process(dump, ref, path, tmp_path / "bad_lambda", lambda4=float("nan"))
    row[10] = 1e308
    row[13] = 1e308
    np.savetxt(dump, [row])
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(ValueError):
        process(dump, ref, path, tmp_path / "nonfinite")
    assert not (tmp_path / "nonfinite").exists()


def test_invalid_and_cuda(tmp_path):
    path = fixture(tmp_path)
    with pytest.raises(ValueError):
        load_ifcs(path, 3)
    np.savez(path, indices3=[[0, 0, 1], [0, 0, 1]], values3=[1., 2.],
             indices4=np.empty((0, 4), int), values4=[])
    with pytest.raises(ValueError):
        load_ifcs(path, 3)
    np.savez(path, indices3=[[0, 0, 1]], values3=[6.],
             indices4=np.empty((0, 4), int), values4=[])
    tables = load_ifcs(path, 3)
    with pytest.raises(ValueError):
        sparse_force(np.ones((1, 3)), tables[3], 0)
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = np.array([[1., 2., 3.], [3., 4., 5.]])
    np.testing.assert_allclose(sparse_force(x, tables[3], 1, "cuda"), sparse_force(x, tables[3], 1))
