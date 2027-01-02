import math
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import interface_steady_inputs as inputs


class SteadyInputsTest(unittest.TestCase):
    def test_counts_groups_and_planes(self):
        az = 5.659340021394772
        width = inputs.bin_width_for(az)
        self.assertEqual([math.ceil(n*az/width) for n in (83, 160)], [83, 160])
        masses = {'Al': 69.723, 'Ga': 69.723, 'As': 74.9216}
        for system, n in (('hetero', 160), ('AlAs', 83), ('GaAs', 83)):
            counts, active = Counter(), Counter()
            for species, x, y, z, mass, bath, bin_id, material in inputs.atoms(system, 5.6, 5.7, az, masses):
                counts[(bin_id, bath)] += 1
                if bath == 0:
                    active[material] += 1
                self.assertEqual(int(z/width), bin_id)
                self.assertGreaterEqual(x, 0); self.assertLess(x, 6*5.6)
                self.assertGreaterEqual(y, 0); self.assertLess(y, 6*5.7)
                self.assertEqual(mass, masses[species])
            self.assertEqual(sum(counts.values()), n*288)
            self.assertEqual(sum(c for (b, bath), c in counts.items() if bath == 3), 2*288)
            self.assertEqual(sum(c for (b, bath), c in counts.items() if bath in (1, 2)), 4*288)
            if system == 'hetero':
                self.assertEqual(active, {0:77*288, 1:77*288})
            else:
                self.assertEqual(sum(active.values()), 77*288)
            warm, geometry, prod = inputs.input_texts(system, -10, az, width, 42, 1000, 5000)
            self.assertIn('ensemble heat_lan 300 200 -10 1 2', warm)
            self.assertIn('ensemble heat_lan 300 200 -10 1 2', prod)
            self.assertNotIn('velocity ', prod)
            lines = geometry.splitlines()
            plane = next(line for line in lines if line.startswith('sampling_planes ')).split()[2:]
            self.assertTrue(all(math.isclose(float(p)/width, round(float(p)/width), abs_tol=1e-12) for p in plane))
            if system == 'hetero':
                self.assertEqual(float(lines[2].split()[2]), float(plane[4]))
                self.assertIn(' 80 157 1 catR', prod)
            else:
                self.assertEqual(lines[2], 'interfaces 0')
                self.assertIn(' 3 80 1 arsenic', prod)

    def test_invalid_counts_and_template(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, potential = root/'model.xyz', root/'nep.txt'
            model.write_text('1\nProperties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:3\n')
            potential.write_text('nep4 3 Al Ga As\n')
            with self.assertRaises(ValueError):
                inputs.reference(model, potential)
            with patch.object(inputs, 'reference', return_value=(5.6, 5.7, 5.65, {'Al':27., 'Ga':70., 'As':75.})):
                with self.assertRaises(ValueError):
                    inputs.generate(root/'not_created', model, potential, warm_steps=1000, production_steps=5001)
                self.assertFalse((root/'not_created').exists())


if __name__ == '__main__':
    unittest.main()
