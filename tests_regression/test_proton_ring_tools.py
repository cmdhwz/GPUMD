#!/usr/bin/env python3
"""Small pair-assignment tests that require no GPU or NetCDF."""
import importlib.util
from pathlib import Path
import tempfile
import sys
import types
import numpy as np

module_path = Path(__file__).resolve().parents[1] / "tools" / "proton_ring.py"
spec = importlib.util.spec_from_file_location("proton_ring", module_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def main():
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        xyz = directory / "model.xyz"
        xyz.write_text(
            '3\nLattice="10 0 0 0 10 0 0 0 10" pbc="T T T" '
            'Properties=species:S:1:pos:R:3\n'
            'O 9 5 5\nH 0 5 5\nO 1.4 5 5\n', encoding="utf-8")
        output = directory / "pairs.dat"
        counts = module.prepare(xyz, output, (2.2, 2.65, .8, 120, .02), None)
        assert counts["OHO"] == 1, counts
        assert output.read_text().splitlines()[-1] == "1 0 2"
        xyz.write_text(xyz.read_text().replace("O 1.4", "Cl 1.4"))
        try:
            module.prepare(xyz, directory / "cl.dat", (2.2, 2.65, .8, 120, .02), None)
        except ValueError as error:
            assert "calibrated" in str(error)
        else:
            raise AssertionError("unconfigured Cl channel must fail")
        counts = module.prepare(xyz, directory / "cl.dat",
                                (2.2, 2.65, .8, 120, .02), (2.2, 2.65, .8, 120, .02))
        assert counts["OHCl"] == 1, counts
        contact_file = directory / "contact.dat"
        module.prepare(xyz, contact_file, (2.2, 2.65, .8, 120, .02),
                       (2.2, 2.65, .8, 120, .02), (1.5, 2.0, 120))
        assert "contact OHCl 1.5 2.0 120" in contact_file.read_text()
        try:
            module.prepare(xyz, directory / "bad.dat", (2.2, 2.65, .8, 120, .02),
                           (2.2, 2.65, .8, 120, .02), (2, 1, 120))
        except ValueError:
            pass
        else:
            raise AssertionError("invalid contact hysteresis must fail")
        xyz.write_text(xyz.read_text().replace("3\n", "4\n", 1) + "H 0.1 5 5\n")
        conflict = directory / "conflict.dat"
        counts = module.prepare(xyz, conflict,
                                (2.2, 2.65, .8, 120, .02), (2.2, 2.65, .8, 120, .02))
        assert counts["conflict"] == 2, counts
        assert conflict.read_text().count("-1 -1 conflict") == 2
    class Dataset:
        def __init__(self, unused):
            self.variables = {
                "pairs": np.array([[1, 0, 2, 0]]),
                "centroid_hist": np.array([[2, 1]], dtype=np.uint64),
                "bead_hist": np.array([[4, 2]], dtype=np.uint64),
                "stats": np.array([[3, 1, 1, 1, 4, 2, 1, 2]], dtype=np.uint64),
                "moments": np.array([[7.2, 0.3]]),
                "events": np.array([[0, 1, 2, 3, 3, 1, -1, 1, 1, 1],
                                    [0, 4, -1, -1, 5, 2, 1, 1, 0, 0]]),
            }
        def __enter__(self):
            return self
        def __exit__(self, *unused):
            return False
        def __getitem__(self, name):
            return self.variables[name]
        def getncattr(self, name):
            return {"time_step_fs": 0.5, "sample_interval": 2, "last_step": 20,
                    "complete": 1, "delta_A": 0.1, "ensemble": "rpmd"}[name]
    sys.modules["netCDF4"] = types.SimpleNamespace(Dataset=Dataset)
    summary = module.summarize("unused")["channels"]["OHO"]
    assert summary["valid_exposure_ps"] == .002
    assert summary["success_fraction"] == .5
    assert summary["success_per_ps"] == 500
    assert summary["strict_channel_coverage"] == 2 / 3
    assert summary["two_well_fraction"] == .5
    class BlockDataset(Dataset):
        def __init__(self, unused):
            super().__init__(unused)
            self.variables["block_range"] = np.array([[2, 6], [8, 20]])
            self.variables["block_valid_steps"] = np.array([[4, 0], [2, 0]])
            self.variables["clip_seen"] = np.array([5, 3, 2])
            self.variables["clip_event"] = np.array([[0, 1, 3, 1, 0], [0, 4, 5, 2, 1]])
            self.variables["event_nearest_id"] = np.array([[8, -1], [-1, 9]])
            self.variables["event_nearest_distance"] = np.array([[2., np.nan], [np.nan, 3.]])
    sys.modules["netCDF4"] = types.SimpleNamespace(Dataset=BlockDataset)
    new = module.summarize("unused")
    assert [b["exposure_ps"] for b in new["channels"]["OHO"]["blocks"]] == [.002, .001]
    assert new["channels"]["OHO"]["blocks"][0]["success_per_ps"] == 500
    assert new["examples"]["success"] == {"seen": 5, "retained": 1}
    assert new["channels"]["OHO"]["event_nearest_ions"]["Na"] == {"observed": 1, "mean_distance_A": 2.}
    assert "contact" not in new["examples"]
    class PimBlockDataset(BlockDataset):
        def getncattr(self, name):
            return "pimd" if name == "ensemble" else super().getncattr(name)
    sys.modules["netCDF4"] = types.SimpleNamespace(Dataset=PimBlockDataset)
    pimblock = module.summarize("unused")
    assert "examples" not in pimblock
    assert pimblock["channels"]["OHO"]["blocks"][0]["exposure_ps"] == .002
    class ClBlockDataset(BlockDataset):
        def __init__(self, unused):
            super().__init__(unused)
            self.variables["pairs"][0, 3] = 1
            self.variables["block_valid_steps"][:, 1] = [6, 2]
        def getncattr(self, name):
            if name == "contact":
                return [1.5, 2.0, -0.5, 1]
            return super().getncattr(name)
    sys.modules["netCDF4"] = types.SimpleNamespace(Dataset=ClBlockDataset)
    clblock = module.summarize("unused")
    assert clblock["channels"]["OHCl"]["blocks"][0]["exposure_ps"] == .003
    assert clblock["channels"]["OHCl"]["contacts_completed"] == 0
    assert "contact" in clblock["examples"]
    class PimDataset(Dataset):
        def getncattr(self, name):
            return "pimd" if name == "ensemble" else super().getncattr(name)
    sys.modules["netCDF4"] = types.SimpleNamespace(Dataset=PimDataset)
    pimd = module.summarize("unused")
    assert "neighbor_event_delays" not in pimd
    assert "success_per_ps" not in pimd["channels"]["OHO"]
    class ClDataset(Dataset):
        def __init__(self, unused):
            super().__init__(unused)
            self.variables["pairs"][0, 3] = 1
    sys.modules["netCDF4"] = types.SimpleNamespace(Dataset=ClDataset)
    ohcl = module.summarize("unused")["channels"]["OHCl"]
    assert "centroid_left_count" not in ohcl and "success_per_ps" not in ohcl
    events = np.array([[0, 1, 1, 2, 2, 1, -1, 0, 0, 0],
                       [0, 3, 3, 4, 4, 1, 1, 0, 0, 0],
                       [0, 5, -1, -1, 5, 3, 1, 0, 0, 0],
                       [0, 7, 7, 8, 8, 1, -1, 0, 0, 0]])
    back = module.back_hops(events, .5, 20)
    assert back["1"]["reversed"] == 1
    assert back["5"]["reversed"] == 1 and back["5"]["censored"] == 1
    blocks = module.event_blocks(events, .5, 20, 5)
    assert blocks[0]["success"] == 3 and blocks[0]["interrupted"] == 1
    assert blocks[0]["exposure_ps"] is None
    survival = module.residence_survival(events, .5, 20)
    assert survival["right"][0]["transfers"] == 1
    assert sum(point["censored"] for curve in survival.values() for point in curve) == 2
    pairs = np.array([[1, 0, 2, 0], [3, 2, 4, 0]])
    adjacent = np.array([[0, 1, 1, 2, 2, 1, -1, 0, 0, 0],
                         [1, 3, 3, 4, 4, 1, -1, 0, 0, 0]])
    assert sum(module.neighbor_delays(pairs, adjacent, .5)["counts"]) == 1
    adjacent = np.vstack([adjacent, [1, 3, -1, -1, 3, 6, 0, 0, 0, 0]])
    assert sum(module.neighbor_delays(pairs, adjacent, .5)["counts"]) == 0
    print("proton pair tool tests passed")


if __name__ == "__main__":
    main()
