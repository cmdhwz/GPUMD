import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))

spec = importlib.util.spec_from_file_location('transport', Path(__file__).resolve().parents[1]/'tools/interface_transport.py')
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)


def fixture(path, scale=1):
    path.mkdir()
    geom = dict(axis='z', pbc=[1,1,0], interfaces_A=[1], box_matrix_A=[1,0,0,0,1,0,0,0,2], bin_edges_A=[0,1,2], sampling_planes_A=[0,2], cross_section_A2=1, bin_count=2)
    (path/'geom_geometry.json').write_text(json.dumps(geom))
    profile=[]; flux=[]; shc=[]
    for step in range(1,9):
        for b in range(2):
            profile.append([step,step,step,b,b,b+1,b+.5,0,0,0,1,step,10,300,3,1,1,-step,step])
        for plane in range(2):
            flux.append([step,step,plane,0,scale*(plane+1),-step-(step%2),step+(step%2)])
    for k in range(4):
        for plane in range(2):
            j=scale*(plane+1)
            for w in [0, np.pi]:
                shc.append([k,2*k+1,2*k+2,2,plane,w,j,j,j,j,j/np.pi])
    np.savetxt(path/'profile.out', profile, header='compute_interface_profile version 3\nbath_energy_sign system_to_bath')
    np.savetxt(path/'flux_plane_flux.out', flux, header='bath counters are cumulative eV with system_to_bath sign\nsampling_planes_A 0 2')
    np.savetxt(path/'flux_shc_blocks.out', shc, header='sampling_planes_A 0 2')


class TransportTest(unittest.TestCase):
    def test_band_weights_match_interpolation(self):
        from interface_vdos import band_matrix
        x=np.array([0., .3, .8, 1.4, 2.]); y=np.array([0., 2., -1., 3., 2.])
        bands=[(.1,.7),(.7,1.8),(0.,2.)]
        actual=np.pi*band_matrix(x,bands) @ y
        expected=[t.integrate(x,y,lo,hi) for lo,hi in bands]
        np.testing.assert_allclose(actual,expected,rtol=1e-14,atol=1e-14)

    def test_bands_restart_and_comparison(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td); run=d/'plus'; run.mkdir(); fixture(run/'p00',2); fixture(run/'p01',2)
            zero=d/'zero'; zero.mkdir(); fixture(zero/'p00',1); fixture(zero/'p01',1)
            minus=d/'minus'; minus.mkdir(); fixture(minus/'p00',0); fixture(minus/'p01',0)
            t.analyze(run,d/'result',4,4,[0,.25,.5],zero,minus)
            result=np.genfromtxt(d/'result'/'bands.csv',delimiter=',',names=True)
            np.testing.assert_allclose(result['mean_W_m2'],[1,1,2,2])
            bath=np.genfromtxt(d/'result'/'bath.csv',delimiter=',',names=True)
            np.testing.assert_allclose(bath['system_to_bath_W_m2'],[-1.602176634e13,1.602176634e13])
            _, boundary=t.read_run(run,8,4,[0,.5])
            np.testing.assert_allclose(boundary[0][3],[-1.602176634e13,1.602176634e13])
            comp=np.genfromtxt(d/'result'/'comparison.csv',delimiter=',',names=True)
            np.testing.assert_allclose(comp['odd_W_m2'],[.5,.5,1,1])
            np.testing.assert_allclose(comp['even_minus_zero_W_m2'],0)
            geom_path=zero/'p00'/'geom_geometry.json'; geom=json.loads(geom_path.read_text())
            geom['axis']='x'; geom_path.write_text(json.dumps(geom))
            with self.assertRaisesRegex(ValueError,'geometry'): t.analyze(run,d/'mismatch',4,4,[0,.25,.5],zero,minus)
            geom['axis']='z'; geom['interfaces_A']=[]; geom_path.write_text(json.dumps(geom))
            with self.assertRaisesRegex(ValueError,'geometry'): t.analyze(run,d/'mismatch',4,4,[0,.25,.5],zero,minus)
            with self.assertRaises(FileExistsError): t.analyze(run,d/'result',4,4,[0,.5])
            with self.assertRaises(ValueError): t.read_run(run,3,4,[0,.5])
            with self.assertRaises(ValueError): t.read_run(run,0,float('nan'),[0,.5])
            (run/'p01').rename(run/'p02')
            with self.assertRaises(ValueError): t.segments(run)
            (run/'p02').rename(run/'p01')
            with open(run/'p01'/'flux_plane_flux.out','a') as f: f.write('1 2\n')
            with self.assertRaises(ValueError): t.read_run(run,0,4,[0,.5])

if __name__ == '__main__': unittest.main()
