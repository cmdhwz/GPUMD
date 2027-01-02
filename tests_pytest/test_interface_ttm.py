import sys
import subprocess
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from interface_ttm import combine, FLUX_W_M2_PER_EV_PS_A2


def fixture(root):
    profile = root / 'profile.out'
    header = ('# compute_interface_profile version 3\n# axis z\n# timestep_fs 1\n'
              '# sample_interval 1\n# output_interval_samples 2\n# bin_width_A 1\n'
              '# box_thickness_A 2\n# cross_section_A2 10\n# bin_count 2\n'
              '# pbc 1 1 0\n# geometry_valid orthogonal_static_runtime_checked\n'
              '# interfaces_A 1\n# bath_energy_sign system_to_bath\n'
              '# columns step time_ps block_start_ps bin_id coordinate_min_A coordinate_max_A '
              'coordinate_center_A material_id bath_mask interface_crossing atom_count '
              'kinetic_energy_eV potential_energy_eV temperature_K dof samples '
              'temperature_samples bath_source_eV bath_sink_eV\n')
    rows = []
    for step in (2, 4):
        for cell in range(2):
            rows.append(f'{step} {step/1000} {(step-1)/1000} {cell} {cell} {cell+1} '
                        f'{cell+.5} {cell} 0 0 2 1 -1 {300+cell} 6 2 2 0 0\n')
    profile.write_text(header + ''.join(rows))
    temp = root / 'temperature.out'
    temp.write_text('# electron temperature snapshots for TTM\n# nx 1 ny 1 nz 2\n'
                    '# active_x 1 1 active_y 1 1 active_z 1 2\n# properties_file yes\n'
                    '# electron_source 0\n# output_interval 2 step(s)\n'
                    '# columns: ix iy iz T_e[K]\n'
                    '# step 0\n1 1 1 400\n1 1 2 300\n'
                    '# step 2\n1 1 1 390\n1 1 2 310\n'
                    '# step 4\n1 1 1 380\n1 1 2 320\n')
    work = root / 'work.out'
    work.write_text('# columns: ix iy iz cumulative_actual_eV cumulative_grid_eV\n'
                    '# step 0\n1 1 1 0 0\n1 1 2 0 0\n'
                    '# step 2\n1 1 1 .002 .001\n1 1 2 -.004 -.003\n'
                    '# step 4\n1 1 1 .005 .002\n1 1 2 -.005 -.005\n')
    props = root / 'props.in'
    props.write_text('1 1 1 1 1 0.1 1\n1 1 2 1 3 0.2 1\n')
    return profile, temp, work, props


class TTMTests(unittest.TestCase):
    def test_signed_counter_increments_and_endpoint_current(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = fixture(Path(directory))
            result = combine(*paths)
        self.assertEqual(len(result), 4)
        row = result[0]
        self.assertEqual(row[:8], (0, 0, 2, 0, .5, 400, 390, 300))
        self.assertAlmostEqual(row[8] / FLUX_W_M2_PER_EV_PS_A2, .1)
        self.assertAlmostEqual(row[9] / FLUX_W_M2_PER_EV_PS_A2, .05)
        self.assertAlmostEqual(row[10] / FLUX_W_M2_PER_EV_PS_A2, .05)
        self.assertAlmostEqual(row[11] / FLUX_W_M2_PER_EV_PS_A2, 120)
        self.assertEqual(result[1][11], 0)
        self.assertAlmostEqual(result[1][8] / FLUX_W_M2_PER_EV_PS_A2, -.2)
        self.assertAlmostEqual(result[2][8] / FLUX_W_M2_PER_EV_PS_A2, .15)

    def test_cli_writes_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = fixture(Path(directory))
            script = Path(__file__).resolve().parents[1] / 'tools/interface_ttm.py'
            result = subprocess.run([sys.executable, str(script), *map(str, paths)],
                                    capture_output=True, text=True, check=True)
            lines = result.stdout.splitlines()
            self.assertEqual(len(lines), 5)
            self.assertIn('electron_upper_face_endpoint_W_m2', lines[0])

    def test_restart_and_misaligned_grid_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = fixture(Path(directory))
            work = paths[2]
            work.write_text(work.read_text() + '# columns: ix iy iz cumulative_actual_eV cumulative_grid_eV\n# step 0\n')
            with self.assertRaisesRegex(ValueError, 'restart'):
                combine(*paths)
        with tempfile.TemporaryDirectory() as directory:
            paths = fixture(Path(directory))
            temp = paths[1]
            temp.write_text(temp.read_text().replace('# step 0', '# step 1'))
            with self.assertRaisesRegex(ValueError, 'step 0'):
                combine(*paths)
        with tempfile.TemporaryDirectory() as directory:
            paths = fixture(Path(directory))
            props = paths[3]
            props.write_text('1 1 1 1 1 0.1 1\n')
            with self.assertRaisesRegex(ValueError, 'incomplete properties'):
                combine(*paths)
        with tempfile.TemporaryDirectory() as directory:
            paths = fixture(Path(directory))
            temp = paths[1]
            temp.write_text(temp.read_text().replace('# output_interval 2', '# output_interval 3'))
            with self.assertRaisesRegex(ValueError, 'output interval'):
                combine(*paths)


if __name__ == '__main__':
    unittest.main()
