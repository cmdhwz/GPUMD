import csv
import io
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import interface_spectra as spectra


def write_dos(path, type_id=0, grid=(0, 2 * math.pi, 4 * math.pi)):
    path.write_text("# columns block block_start_ps block_end_ps samples origins_lag0 bin_id type_id direction omega_rad_ps raw_C0_A2_ps2 analytic_integral_0_max_over_pi exported_grid_trapezoid_0_max_over_pi vdos_A2_ps\n" + "".join(f"0 0 10 100 100 1 {type_id} x {x:.17g} 0 0 0 {x:.17g}\n" for x in grid))


def test_dos_interpolated_band_and_temperature(tmp_path, capsys):
    path = tmp_path / "dos.out"
    write_dos(path)
    spectra.main(["dos", str(path), "--type", "0", "--mass-amu", "1", "--band", "0.5", "1.5"])
    row = next(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert float(row["band_v2_A2_ps2"]) == pytest.approx(4 * math.pi)
    assert float(row["kinetic_equivalent_K"]) == pytest.approx(4 * math.pi * spectra.AMU * 1e4 / spectra.KB)


def test_shc_paired_difference(tmp_path, capsys):
    path = tmp_path / "shc.out"
    path.write_text("# columns block block_start_ps block_end_ps block_samples plane_id omega_rad_ps C0_W_m2 mean_flux_W_m2 analytic_integral_0_max_W_m2 exported_grid_trapezoid_0_max_W_m2 jomega_W_m2_per_rad_ps\n" + "".join(f"0 0 10 100 {plane} {x:.17g} 0 0 0 0 {plane + 1}\n" for plane in (0, 1) for x in (0, 2 * math.pi, 4 * math.pi)))
    spectra.main(["shc", str(path), "--upstream", "0", "--downstream", "1", "--band", "0.5", "1.5"])
    row = next(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert float(row["downstream_minus_upstream_W_m2"]) == pytest.approx(2 * math.pi)
    path.write_text(path.read_text().replace("0 0 10 100 1", "0 1 10 100 1"))
    with pytest.raises(SystemExit):
        spectra.main(["shc", str(path), "--upstream", "0", "--downstream", "1", "--band", "0", "1"])


@pytest.mark.parametrize("type_id,grid,band", [(-1, (0, 6.3, 12.6), (0, 1)), (0, (0, 6.3, 6.3), (0, 1)), (0, (0, 6.3, 12.6), (0, 3)), (0, (0, float('nan'), 12.6), (0, 1))])
def test_invalid_data_rejected(tmp_path, type_id, grid, band):
    path = tmp_path / "dos.out"
    write_dos(path, type_id, grid)
    with pytest.raises(SystemExit):
        spectra.main(["dos", str(path), "--type", "0", "--mass-amu", "1", "--band", *map(str, band)])


def write_compact(path, kind, complete=True, type_id=0):
    import numpy as np
    with path.open('wb') as f:
        if kind == 'dos':
            f.write(f'NEMD1 DOS 3 3 10 0.1 3 {10*math.pi:.17g} 1 2 {type_id}\n'.encode())
        else:
            f.write(f'NEMD1 SHC 2 3 10 0.1 3 {10*math.pi:.17g} 10 1 2\n'.encode())
        np.array([3, 1, 2, 0, 0], dtype='<f8').tofile(f)
        if kind == 'dos':
            np.array([2, 4, np.nan], dtype='<f8').tofile(f)
            np.array([[.5, .25], [.5, .25], [np.nan, np.nan]], dtype='<f4').tofile(f)
        else:
            np.array([[2, 3, 5, 7, 11], [4, 13, 17, 19, 23]], dtype='<f8').tofile(f)
        if complete:
            np.array([0, np.nan, np.nan, np.nan, np.nan], dtype='<f8').tofile(f)
            np.zeros((3 if kind == 'dos' else 2, 3), dtype='<f4' if kind == 'dos' else '<f8').tofile(f)


def test_compact_dos_analytic_hann_and_count(tmp_path, capsys):
    path = tmp_path / 'dos'
    write_compact(path, 'dos')
    spectra.main(['dos', str(path), '--type', '0', '--mass-amu', '4', '--band', '0', '2.5'])
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert rows[0]['record_block_count'] == '3'
    assert float(rows[0]['record_start_ps']) == 1
    assert float(rows[0]['record_end_ps']) == 2
    assert float(rows[0]['band_v2_A2_ps2']) == pytest.approx(1 + 1/math.pi)
    assert float(rows[0]['kinetic_equivalent_K']) == pytest.approx(4*spectra.AMU*(1+1/math.pi)*1e4/spectra.KB)
    assert math.isnan(float(rows[2]['band_v2_A2_ps2']))
    write_compact(path, 'dos', type_id=-1)
    with pytest.raises(SystemExit):
        spectra.main(['dos', str(path), '--type', '0', '--mass-amu', '4', '--band', '0', '2.5'])


def test_compact_shc_interleaving_and_truncation(tmp_path, capsys):
    path = tmp_path / 'shc'
    write_compact(path, 'shc')
    args = ['shc', str(path), '--upstream', '0', '--downstream', '1', '--band', '0', '2.5']
    spectra.main(args)
    row = next(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert row['record_block_count'] == '3'
    assert float(row['upstream_W_m2']) == pytest.approx(1+8/math.pi)
    assert float(row['downstream_W_m2']) == pytest.approx(2+30/math.pi)
    assert float(row['downstream_minus_upstream_W_m2']) == pytest.approx(1+22/math.pi)
    write_compact(path, 'shc', complete=False)
    with pytest.raises(SystemExit):
        spectra.main(args)
    assert 'missing its final record' in capsys.readouterr().err
    write_compact(path, 'shc')
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(SystemExit):
        spectra.main(args)


def test_compact_profile_kind_and_direct_import(tmp_path, capsys, monkeypatch):
    import numpy as np
    path = tmp_path / 'profile'
    with path.open('wb') as f:
        f.write(b'NEMD1 PROFILE 1 0 1 1 1 geom\n')
        np.array([1], dtype='<i4').tofile(f)
    args = ['dos', str(path), '--type', '0', '--mass-amu', '1', '--band', '0', '1']
    with pytest.raises(SystemExit):
        spectra.main(args)
    assert 'kind does not match' in capsys.readouterr().err
    write_compact(path, 'dos')
    monkeypatch.delitem(sys.modules, 'nemd_compact', raising=False)
    monkeypatch.setattr(sys, 'path', [p for p in sys.path if Path(p).resolve() != Path(spectra.__file__).parent.resolve()])
    spectra.main(args)
    assert next(csv.DictReader(io.StringIO(capsys.readouterr().out)))['record_block_count'] == '3'
