"""Run with: python test_ttm_work.py <gpumd> <fixture_prepare> <carbon_model>."""
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def run(args, cwd):
    return subprocess.run(args, cwd=cwd, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT)


def rows(path):
    return [line.split() for line in path.read_text().splitlines()
            if line.strip() and not line.startswith("#")]


def snapshots(path):
    result = {}
    for line in path.read_text().splitlines():
        if line.startswith("# step "):
            step = int(line.split()[2])
            assert step not in result, (path, step)
            result[step] = []
        elif line and not line.startswith("#"):
            result[step].append([float(x) for x in line.split()])
    return result


def prepare(directory, prepare_exe, model):
    directory.mkdir()
    p = run([prepare_exe, "smoke", str(directory), model], directory)
    assert p.returncode == 0, p.stdout
    xyz = directory / "model.xyz"
    xyz.write_text(xyz.read_text().replace('pbc="T T F"', 'pbc="T T T"'))
    geometry = directory / "geometry.in"
    geometry.write_text(geometry.read_text().replace("bin_group 2\n", ""))
    inp = directory / "run.in"
    text = inp.read_text()
    text = text.replace("ensemble nve", "ensemble heat_ttm 300 20 20 0 1 0 2 "
                        "1.0 1.0 0.005 0.02 0.0 100.0 1 1 6 300 "
                        "ttm_out_interval 5 ttm_work 1")
    text = "\n".join("time_step 0.2" if line.startswith("time_step ") else line
                     for line in text.splitlines()) + "\n"
    text = text.replace("run 12", "compute_interface_shc 1 4 8 65 100 1.5 flux\nrun 12")
    inp.write_text(text)


def main():
    assert len(sys.argv) == 4, __doc__
    executable, preparer, model = [str(Path(arg).resolve()) for arg in sys.argv[1:]]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        work = root / "valid"
        prepare(work, preparer, model)
        result = run([executable], work)
        assert result.returncode == 0, result.stdout
        exchange = snapshots(work / "ttm_energy_exchange.out")
        temperature = snapshots(work / "ttm_electron_temperature.out")
        assert sorted(exchange) == [0, 5, 10, 12], sorted(exchange)
        assert sorted(temperature) == [0, 5, 10], sorted(temperature)
        for step, cells in exchange.items():
            assert len(cells) == 6 and all(len(c) == 5 for c in cells), (step, cells)
            assert all(math.isfinite(x) for c in cells for x in c), (step, cells)
        assert all(c[3] == 0 and c[4] == 0 for c in exchange[0])
        assert any(abs(c[3]) > 1e-12 for c in exchange[12])
        assert any(abs(c[4]) > 1e-12 for c in exchange[10])
        # Ce=rho_e=1 and a six-cell grid; diffusion conserves the cell sum.
        volume = 21.402 ** 3 / 6
        delta = volume * sum(a[3] - b[3] for a, b in zip(temperature[0], temperature[10]))
        grid = sum(c[4] for c in exchange[10])
        assert math.isclose(grid, delta, rel_tol=1e-5, abs_tol=1e-4), (grid, delta)
        profile = {int(r[0]): tuple(map(float, r[-2:]))
                   for r in rows(work / "native_profile.out")}
        flux = rows(work / "flux_plane_flux.out")
        assert flux and profile
        for row in flux:
            step = int(row[0])
            bath = tuple(map(float, row[-2:]))
            assert step in profile and all(math.isfinite(x) for x in bath), row
            assert all(math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-10)
                       for x, y in zip(bath, profile[step])), (row, profile[step])
        # The same coupled heat-bath and interface actions also run with open z.
        open_work = root / "open_z"
        prepare(open_work, preparer, model)
        xyz = open_work / "model.xyz"
        xyz.write_text(xyz.read_text().replace('pbc="T T T"', 'pbc="T T F"'))
        result = run([executable], open_work)
        assert result.returncode == 0, result.stdout
        open_exchange = snapshots(open_work / "ttm_energy_exchange.out")
        assert any(abs(c[3]) > 1e-12 for c in open_exchange[12])
        assert rows(open_work / "native_profile.out") and rows(open_work / "flux_plane_flux.out")

        # With zero coupling and a temperature step at the last grid cell,
        # one diffusion step reaches the first cell only across a periodic face.
        first_cells = []
        for periodic in (False, True):
            case = root / ("diff_periodic" if periodic else "diff_open")
            prepare(case, preparer, model)
            if not periodic:
                xyz = case / "model.xyz"
                xyz.write_text(xyz.read_text().replace('pbc="T T T"', 'pbc="T T F"'))
            (case / "te.in").write_text(''.join(
                f"1 1 {i} {600 if i == 6 else 300}\n" for i in range(1, 7)))
            (case / "props.in").write_text(''.join(
                f"1 1 {i} 1 100 0 0\n" for i in range(1, 7)))
            inp = case / "run.in"
            text = inp.read_text().replace("ttm_out_interval 5 ttm_work 1",
                "ttm_out_interval 1 ttm_work 1 ttm_infile te.in ttm_properties_file props.in")
            text = text.replace("run 12", "run 1")
            text = "\n".join(line for line in text.splitlines()
                             if not line.startswith(("compute_interface_dos ", "compute_interface_shc "))) + "\n"
            inp.write_text(text)
            result = run([executable], case)
            assert result.returncode == 0, result.stdout
            temperatures = snapshots(case / "ttm_electron_temperature.out")
            first_cells.append(temperatures[1][0][3])
            assert math.isclose(sum(c[3] for c in temperatures[1]), 2100, abs_tol=1e-6)
        assert math.isclose(first_cells[0], 300, abs_tol=1e-8), first_cells
        assert first_cells[1] > 300.01, first_cells

        overlap = root / "fixed_overlap"
        prepare(overlap, preparer, model)
        inp = overlap / "run.in"
        inp.write_text(inp.read_text().replace("ensemble heat_ttm", "fix 0 2\nensemble heat_ttm"))
        result = run([executable], overlap)
        assert result.returncode != 0 and "TTM coupled group cannot overlap" in result.stdout, result.stdout

        mismatch = root / "mismatch"
        prepare(mismatch, preparer, model)
        geometry = mismatch / "geometry.in"
        geometry.write_text(geometry.read_text().replace("bath_groups 0 0 1", "bath_groups 0 1 0"))
        result = run([executable], mismatch)
        assert result.returncode != 0 and "must match the active heat ensemble" in result.stdout, result.stdout
        for name in ("ttm_electron_temperature.out", "ttm_energy_exchange.out"):
            collision = root / name
            prepare(collision, preparer, model)
            inp = collision / "run.in"
            inp.write_text(inp.read_text().replace("native_profile.out", name))
            result = run([executable], collision)
            assert result.returncode != 0 and "collides with another output" in result.stdout, result.stdout
    print("TTM work, heat bath, and collision checks passed")


if __name__ == "__main__":
    main()

