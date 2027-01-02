import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("modal", Path(__file__).resolve().parents[1] / "tools/interface_modal_power.py")
modal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(modal)


def fixture(tmp_path, **extra):
    reference = tmp_path / "ref.npz"
    values = dict(atom_id=np.array([0]), mass_amu=np.array([4.]),
                  equilibrium_A=np.zeros((1, 3)), eigenvectors=np.eye(3),
                  omega_rad_ps=np.array([2., 0., 0.]))
    values.update(extra)
    np.savez(reference, **values)
    dump = tmp_path / "atoms.out"
    # Q=2, Qdot=6, F_modal=-4 for the first mode.
    np.savetxt(dump, np.array([[0, 1, .2, 0, 1, 0, 0, 1, 0, 0, 3, 0, 0, -8, 0, 0, 0],
                               [1, 2, .4, 0, 1, 0, 0, 1, 0, 0, 3, 0, 0, -8, 0, 0, 0]]))
    return dump, reference


def test_analytic_and_streaming(tmp_path):
    dump, ref = fixture(tmp_path, ifc3=np.array([[0, 0, 0, 3.]]),
                        ifc4=np.array([[0, 0, 0, 0, 6.]]))
    out = tmp_path / "out"
    modal.process(dump, ref, out, block_frames=1)
    rows = np.loadtxt(out)
    assert rows.shape == (6, 12)
    first = rows[0]
    assert first[4:7] == pytest.approx([2, 6, -4])
    assert first[7] == pytest.approx(.5 * modal.AMU_A2_PS2_EV * (36 + 16))
    assert first[8] == pytest.approx(6 * (-4 + modal.AMU_A2_PS2_EV * 8))
    assert first[9:11] == pytest.approx([-36, -48])
    assert first[11] == pytest.approx(first[8] + 84)


def test_missing_ifc_and_invalid_frames(tmp_path):
    dump, ref = fixture(tmp_path)
    out = tmp_path / "out"
    modal.process(dump, ref, out)
    assert np.isnan(np.loadtxt(out)[:, 9:]).all()
    data = np.loadtxt(dump)
    data[1, 3] = 1
    np.savetxt(dump, data)
    with pytest.raises(ValueError, match="atom IDs"):
        modal.process(dump, ref, tmp_path / "bad")


def test_invalid_reference(tmp_path):
    dump, ref = fixture(tmp_path, ifc3=np.array([[0, 1, 1, 3.]]))
    with pytest.raises(ValueError, match="fully expanded"):
        modal.process(dump, ref, tmp_path / "out")
    dump, ref = fixture(tmp_path, eigenvectors=np.ones((3, 3)))
    with pytest.raises(ValueError, match="orthonormal"):
        modal.process(dump, ref, tmp_path / "out2")


def test_integer_ifc_partner_channels_and_atomic_output(tmp_path):
    dump, ref = fixture(tmp_path, ifc3=np.array([[0, 1, 1, 3], [1, 0, 1, 3], [1, 1, 0, 3]]))
    data = np.loadtxt(dump)
    data[:, 8] = 2
    data[:, 11] = 1
    np.savetxt(dump, data)
    out, channels = tmp_path / "out", tmp_path / "channels"
    modal.process(dump, ref, out, 1, channels)
    rows = np.loadtxt(out)
    result = np.loadtxt(channels)
    np.testing.assert_array_equal(result[:, :5], [[3, 0, 1, 1, -1], [3, 1, 0, 1, -1]])
    assert result[:, 5] == pytest.approx([-144, -48])
    assert result[:, 5] == pytest.approx(rows[:2, 9])
    data[1, 2] = .5
    data = np.vstack([data, data[1]])
    data[2, :3] = [2, 3, .9]
    np.savetxt(dump, data)
    with pytest.raises(ValueError, match="uniformly spaced"):
        modal.process(dump, ref, tmp_path / "bad", 1, tmp_path / "bad_channels")
    assert not (tmp_path / "bad").exists()
    assert not (tmp_path / "bad_channels").exists()
    with pytest.raises(FileExistsError):
        modal.process(dump, ref, out, 1, tmp_path / "other")
    with pytest.raises(ValueError, match="distinct"):
        modal.process(dump, ref, dump)


def test_complex_and_unsigned_ids_rejected(tmp_path):
    dump, ref = fixture(tmp_path, equilibrium_A=np.zeros((1, 3), complex))
    with pytest.raises(ValueError, match="real numeric"):
        modal.process(dump, ref, tmp_path / "out")
    dump, ref = fixture(tmp_path, atom_id=np.array([2, 1], dtype=np.uint64),
                        mass_amu=np.ones(2), equilibrium_A=np.zeros((2, 3)),
                        eigenvectors=np.eye(6), omega_rad_ps=np.ones(6))
    with pytest.raises(ValueError, match="strictly increasing"):
        modal.process(dump, ref, tmp_path / "out")


def test_grouped_channels_and_labels(tmp_path):
    dump, ref = fixture(tmp_path,
                        ifc3=np.array([[0, 1, 1, 3], [1, 0, 1, 3], [1, 1, 0, 3]]),
                        mode_side=np.array(['L', 'R', 'mixed']),
                        mode_branch=np.array(['A', 'O', 'mixed']))
    data = np.loadtxt(dump)
    data[:, 8], data[:, 11] = 2, 1
    np.savetxt(dump, data)
    out, channels, grouped = (tmp_path / name for name in ('out', 'channels', 'grouped'))
    modal.process(dump, ref, out, 1, channels, grouped)
    raw = channels.read_text().splitlines()[1:]
    groups = [line.split('\t') for line in grouped.read_text().splitlines()[1:]]
    assert raw[0].split()[:5] == ['3', '0', '1', '1', '-1']
    assert len(raw[0].split()) == 6
    assert np.loadtxt(channels).shape == (2, 6)
    assert groups == [['3', 'L', 'A', 'R:O,R:O', '-144'],
                      ['3', 'R', 'O', 'L:A,R:O', '-48']]
    assert sum(float(row[-1]) for row in groups) == pytest.approx(
        sum(float(row.split()[5]) for row in raw))
    modal.process(dump, ref, tmp_path / 'out2', grouped=tmp_path / 'grouped2')
    assert (tmp_path / 'grouped2').read_text() == grouped.read_text()
    with pytest.raises(FileExistsError):
        modal.process(dump, ref, tmp_path / 'out3', grouped=grouped)
    assert not (tmp_path / 'out3').exists()


def test_grouped_rejects_missing_or_unsafe_labels(tmp_path):
    ifc = np.array([[0, 0, 0, 3.]])
    dump, ref = fixture(tmp_path, ifc3=ifc)
    with pytest.raises(ValueError, match='requires mode_side'):
        modal.process(dump, ref, tmp_path / 'out', grouped=tmp_path / 'grouped')
    dump, ref = fixture(tmp_path, ifc3=ifc, mode_side=np.array(['L', 'R', 'I']))
    with pytest.raises(ValueError, match='provided together'):
        modal.process(dump, ref, tmp_path / 'out')
    dump, ref = fixture(tmp_path, ifc3=ifc, mode_side=np.array(['L', 'R', 'I']),
                        mode_branch=np.array(['A', 'O', 'bad:label']))
    with pytest.raises(ValueError, match='invalid mode_branch'):
        modal.process(dump, ref, tmp_path / 'out', grouped=tmp_path / 'grouped')
    assert not (tmp_path / 'out').exists()
    assert not (tmp_path / 'grouped').exists()


def test_grouped_sums_distinct_raw_modes(tmp_path):
    dump, ref = fixture(tmp_path, ifc3=np.array([[0, 0, 0, 3.], [1, 1, 1, 3.]]),
                        mode_side=np.array(['mixed', 'mixed', 'I']),
                        mode_branch=np.array(['A', 'A', 'mixed']))
    data = np.loadtxt(dump)
    data[:, 8], data[:, 11] = 2, 1
    np.savetxt(dump, data)
    grouped = tmp_path / 'groups'
    modal.process(dump, ref, tmp_path / 'out', channels=tmp_path / 'raw', grouped=grouped)
    lines = grouped.read_text().splitlines()
    assert len(lines) == 2
    assert lines[1].split('\t') == ['3', 'mixed', 'A', 'mixed:A,mixed:A', '-84']
