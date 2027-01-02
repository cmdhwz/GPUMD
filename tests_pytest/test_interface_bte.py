import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import interface_bte as bte


class BteTest(unittest.TestCase):
    def test_ballistic_and_diffusive(self):
        zero = np.zeros((2, 2))
        ballistic = bte.layer([1., 1.], [2., -2.], zero, zero, 3., 4)
        energy, top, bottom = bte.forward([ballistic], [])
        self.assertAlmostEqual(top.real, 2.)
        self.assertAlmostEqual(bottom.real, 2.)
        self.assertAlmostEqual(bte.dc_resistance([ballistic], [])[1], 0.)
        collision = np.array([[1., -1.], [-1., 1.]])
        diffusive = bte.layer([1., 1.], [2., -2.], collision, zero, 20., 10000)
        resistance, bulk = bte.dc_resistance([diffusive], [])
        self.assertAlmostEqual(bulk, 5.)
        self.assertLess(abs(resistance - 5.5), .006)
        _, jt, jb = bte.forward([diffusive], [], top_temperature=1., bottom_temperature=1.)
        self.assertAlmostEqual(abs(jt)+abs(jb), 0.)
        self.assertEqual(len(energy), 4)

    def test_diamond_exact_gray_and_bulk_bound(self):
        collision = np.array([[1., -1.], [-1., 1.]])
        zero = np.zeros((2, 2))
        for cells in (1, 2, 32):
            film = bte.layer([1., 1.], [2., -2.], collision, zero, 20., cells)
            resistance, bulk = bte.dc_resistance([film], [])
            self.assertAlmostEqual(resistance, 5.5, places=11)
            self.assertAlmostEqual(bulk, 5.)
        a = 1e11*collision
        scatter = np.array([[.25, .75], [.75, .25]])
        for cells in (32, 128, 512):
            layers = [bte.layer([8e5, 8e5], [4800., -4800.], a, factor*a, 1e-6, cells)
                      for factor in (.3, .9)]
            total, bulk = bte.dc_resistance(layers, [scatter])
            self.assertGreaterEqual(total, bulk)
            self.assertAlmostEqual(total*1e9, 17.7083333333, places=7)
            self.assertAlmostEqual(bulk*1e9, 17.3611111111, places=7)
        with self.assertRaises(ValueError):
            bte.layer([1., np.nan], [2., -2.], zero, zero, 1., 2)
        with self.assertRaises(ValueError):
            bte.forward([film], [], omega=np.inf)
        with self.assertRaises(ValueError):
            bte.forward([film], [], omega=1j)

    def test_interfaces_and_ac(self):
        z = np.zeros((2, 2))
        a = bte.layer([1., 1.], [2., -2.], z, z, 1., 2)
        s = np.array([[0., 1.], [1., 0.]])
        _, top, bottom = bte.forward([a, a], [s])
        self.assertAlmostEqual(top.real, 2.)
        self.assertAlmostEqual(bottom.real, 2.)
        self.assertTrue(np.isfinite(bte.response([a], [], 1., 2.)))
        energy, top, bottom = bte.forward([a, a], [s], omega=1.3)
        stored = sum(np.sum(e)*.5 for e in energy)
        self.assertAlmostEqual(abs(top-bottom-1.3j*stored), 0.)
        total, _ = bte.dc_resistance([a, a], [np.eye(2)])
        self.assertTrue(np.isinf(total))
        b = bte.layer([1., 1., 1., 1.], [1., 1., -1., -1.], np.zeros((4, 4)), np.zeros((4, 4)), 1., 2)
        s34 = np.array([[0., 1., 1.], [.5, 0., 0.], [.5, 0., 0.]])
        _, top, bottom = bte.forward([a, b], [s34])
        self.assertAlmostEqual(top.real, bottom.real)
        with self.assertRaises(ValueError): bte.interface(a, a, np.zeros((2, 2)))
        with self.assertRaises(ValueError): bte.layer([1., 2.], [2., -2.], z, z, 1., 1)
        with self.assertRaises(ValueError): bte.layer([1., 1.], [2., -2.], np.eye(2), z, 1., 1)
        with self.assertRaises(ValueError): bte.layer([1., 1.], [2., -2.], -np.array([[1., -1.], [-1., 1.]]), z, 1., 1)

    def test_fourier_fit(self):
        length, k, capacity = 2e-6, 3.7, 1.8e6
        self.assertAlmostEqual(bte.fourier_response([(length, k, capacity)], 0).real, length/k)
        self.assertAlmostEqual(bte.fourier_response([(length, k, capacity)], 0, G=2e6).real, length/k+1/2e6)
        w = np.array([1e4, 2e5, 3e6])
        stack = [(1e-7, 10., 2e6), (length, k, capacity), (5e-7, 4., 1e6)]
        data = np.array([bte.fourier_response(stack, x) for x in w])
        fit, error = bte.fit_conductivity(w, data, stack, 1, (0.1, 20.))
        self.assertAlmostEqual(fit, k, places=7)
        self.assertLess(error, 1e-30)
        self.assertAlmostEqual(bte.harmonic_sum([1., 2.], [1., 2j], lambda x: x), 1+4j)


if __name__ == '__main__':
    unittest.main()
