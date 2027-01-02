import importlib.util
import tempfile
import unittest
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location('wave', Path(__file__).resolve().parents[1] / 'tools/interface_wave.py')
wave = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wave)


class WaveTest(unittest.TestCase):
    def test_direction_energy_phase_and_streaming(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            e = np.array([[1, 1j, 0], [1j, 1, 0]]) / np.sqrt(2)
            ref = d/'ref.npz'
            np.savez(ref, atom_id=[0], mass_amu=[4.], equilibrium_A=[[0., 0., 0.]], eigenvectors=e,
                     omega_rad_ps=[2., 2.], vg_z_A_ps=[-3., 3.], partner=[1, 0], volume_A3=10.)
            # A pure negative-vg traveling excitation with a complex amplitude.
            amp = 1+2j
            x = 2*np.real(e[0]*amp/np.sqrt(4))/2
            v = 2*np.real(-2j*e[0]*amp/np.sqrt(4))/2
            row = np.zeros((2, 17)); row[:, 0] = [0, 1]; row[:, 1] = [1, 2]; row[:, 2] = [.1, .2]
            row[:, 7:10] = x; row[:, 10:13] = v
            np.savetxt(d/'dump', row)
            wave.process(d/'dump', ref, d/'out', 1)
            a = np.loadtxt(d/'out')
            np.testing.assert_allclose(a[:2, 5]+1j*a[:2, 6], [amp, 0], atol=1e-14)
            self.assertAlmostEqual(a[0, 7], wave.C*2*abs(amp)**2)
            self.assertAlmostEqual(a[0, 9], -3*a[0, 7]/10)
            self.assertAlmostEqual(a[0, 8], a[0, 7]/(wave.HBAR*2))
            with self.assertRaises(FileExistsError):
                wave.process(d/'dump', ref, d/'out')
            row[1, 3] = 2; np.savetxt(d/'dump', row)
            with self.assertRaises(ValueError):
                wave.process(d/'dump', ref, d/'bad', 1)
            self.assertFalse((d/'bad').exists())
            np.savez(ref, atom_id=[0], mass_amu=[4.], equilibrium_A=[[0., 0., 0.]], eigenvectors=e,
                     omega_rad_ps=[0., 0.], vg_z_A_ps=[-3., 3.], partner=[1, 0], volume_A3=10.)
            with self.assertRaises(ValueError):
                wave.reference(ref)

    def test_packet_summary_and_response(self):
        import json
        with tempfile.TemporaryDirectory() as td:
            d=Path(td); e=np.array([[1,1j,0],[1j,1,0]])/np.sqrt(2)
            ref=d/'r.npz'; np.savez(ref, atom_id=[0], mass_amu=[4.], equilibrium_A=[[0.,0.,0.]], eigenvectors=e, omega_rad_ps=[2.,2.], vg_z_A_ps=[-3.,3.], partner=[1,0], volume_A3=10.)
            model=d/'model.xyz'; model.write_text('1\nProperties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:2\nX 0 0 0 4 0 0 0 7 8\n')
            target=np.array([1+2j, 3-1j]); np.savez(d/'amp.npz', amplitude=target)
            wave.wavepacket(model,ref,d/'amp.npz',d/'packet.xyz',d/'report.json')
            row=(d/'packet.xyz').read_text().splitlines()[2].split(); self.assertEqual(row[-2:],['7','8'])
            frame=np.zeros((1,1,17)); frame[0,0,7:10]=np.array(row[1:4],float); frame[0,0,10:13]=np.array(row[5:8],float)*1000
            np.testing.assert_allclose(wave.amplitudes(frame,wave.reference(ref))[0],target,atol=1e-14)
            info=json.loads((d/'report.json').read_text()); self.assertAlmostEqual(info['harmonic_injection_eV'],wave.C*2*np.sum(abs(target)**2))
            data=np.zeros((8,17)); data[:,0]=np.arange(8); data[:,1]=np.arange(1,9); data[:,2]=np.arange(1,9)*.1
            data[:,7:10]=frame[0,0,7:10]; data[:,10:13]=frame[0,0,10:13]
            np.savetxt(d/'drive',data); control=data.copy(); control[:,7:13]=0; np.savetxt(d/'control',control)
            wave.summarize(d/'drive',ref,d/'summary',bulk=d/'control',sed=d/'sed.npz',max_frames=8)
            result=np.loadtxt(d/'summary'); self.assertEqual(result[0],1); self.assertEqual(result[1],0)
            self.assertAlmostEqual(result[13],wave.C*2*abs(target[1])**2)
            with np.load(d/'sed.npz') as result: self.assertEqual(result['power'].shape,(8,2))
            wave.response([str(d/'drive'),str(d/'drive')],[str(d/'control'),str(d/'control')],[2.,2.],ref,d/'response')
            result=np.loadtxt(d/'response'); self.assertAlmostEqual(result[0,4],wave.C*2*abs(target[0])**2/2); self.assertEqual(result[0,5],0)
            with self.assertRaises(FileExistsError): wave.wavepacket(model,ref,d/'amp.npz',d/'packet.xyz',d/'report2.json')
            with self.assertRaises(ValueError): wave.summarize(d/'drive',ref,d/'bad',max_frames=2)
            self.assertFalse((d/'bad').exists())
            control[2,2]=.31; np.savetxt(d/'control',control)
            with self.assertRaises(ValueError): wave.response([str(d/'drive')],[str(d/'control')],[1.],ref,d/'badresponse')
            self.assertFalse((d/'badresponse').exists())

    def test_standing_wave_coherence_and_sed_alias(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td); e=np.array([[1,1j,0],[1j,1,0]])/np.sqrt(2)
            ref=d/'r.npz'; np.savez(ref, atom_id=[0], mass_amu=[4.], equilibrium_A=[[0.,0.,0.]], eigenvectors=e, omega_rad_ps=[2.,2.], vg_z_A_ps=[-3.,3.], partner=[1,0], volume_A3=10.)
            data=np.zeros((64,17)); data[:,0]=np.arange(64); data[:,1]=np.arange(1,65); data[:,2]=np.arange(1,65)*np.pi/16
            for i,t in enumerate(data[:,2]):
                a=np.array([1+2j,3-1j])*np.exp(-2j*t)
                data[i,7:10]=2*np.real((a/2)@e)/2
                data[i,10:13]=2*np.real((-2j*a/2)@e)/2
            np.savetxt(d/'dump',data)
            wave.summarize(d/'dump',ref,d/'summary',sed=d/'sed.npz')
            row=np.loadtxt(d/'summary'); self.assertAlmostEqual(row[17],1.,places=12)
            data[:,2]=np.arange(1,65)*2; np.savetxt(d/'dump',data)
            with self.assertRaisesRegex(ValueError,'aliases'): wave.summarize(d/'dump',ref,d/'alias',sed=d/'alias.npz')
            self.assertFalse((d/'alias').exists()); self.assertFalse((d/'alias.npz').exists())

    def test_packet_interference_and_row_ids(self):
        import json
        with tempfile.TemporaryDirectory() as td:
            d=Path(td); e=np.array([[1,1j,0],[1j,1,0]])/np.sqrt(2)
            ref=d/'r.npz'; np.savez(ref, atom_id=[0], mass_amu=[4.], equilibrium_A=[[0.,0.,0.]], eigenvectors=e, omega_rad_ps=[2.,2.], vg_z_A_ps=[-3.,3.], partner=[1,0], volume_A3=10.)
            model=d/'model'; model.write_text('1\nProperties=species:S:1:pos:R:3:mass:R:1:vel:R:3:id:I:1:group:I:1\nX 0 0 0 4 0.001 0 0 999 7\n')
            target=np.array([1+2j, 0j]); np.savez(d/'amp.npz',amplitude=target)
            wave.wavepacket(model,ref,d/'amp.npz',d/'packet',d/'report')
            baseline=np.zeros((1,1,17)); baseline[0,0,10]=1
            a0=wave.amplitudes(baseline,wave.reference(ref))[0]
            expected=np.sum(wave.C*2*(abs(a0+target)**2-abs(a0)**2))
            report=json.loads((d/'report').read_text()); self.assertAlmostEqual(report['harmonic_injection_eV'],expected)
            self.assertNotAlmostEqual(report['interference_eV'],0,places=10)
            self.assertEqual((d/'packet').read_text().splitlines()[2].split()[-2:],['999','7'])

    def test_projection_cache_with_direct_dictionary(self):
        e = np.array([[1, 1j, 0], [1j, 1, 0]]) / np.sqrt(2)
        r = dict(atom_id=np.array([0]), mass_amu=np.array([4.]),
                 equilibrium_A=np.zeros((1, 3)), eigenvectors=e,
                 omega_rad_ps=np.array([2., 2.]))
        data = np.zeros((1, 1, 17))
        data[0, 0, 7:10] = [1, 2, 0]
        first = wave.amplitudes(data, r)
        basis, root = r['_projection_basis'], r['_sqrt_mass']
        np.testing.assert_allclose(wave.amplitudes(data, r), first)
        self.assertIs(r['_projection_basis'], basis)
        self.assertIs(r['_sqrt_mass'], root)

if __name__ == '__main__':
    unittest.main()
