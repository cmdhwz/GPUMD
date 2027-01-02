import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'tools'))
spec=importlib.util.spec_from_file_location('vdos',root/'tools/interface_vdos.py'); v=importlib.util.module_from_spec(spec); spec.loader.exec_module(v)


def fixture(path, scale, blocks):
    path.mkdir()
    (path/'geom_geometry.json').write_text(json.dumps({'axis':'z','pbc':[1,1,0], 'interfaces_A':[1],
        'box_matrix_A':[1,0,0,0,1,0,0,0,2], 'sampling_planes_A':[0,2], 'cross_section_A2':1,
        'bin_count':2,'bin_edges_A':[0,1,2]}))
    groups=[[0,0,0,0,0,0,0,0,0,2,0],[1,0,0,0,0,0,0,0,0,2,0],[2,0,0,0,0,0,0,0,0,4,1],[3,1,0,1,0,0,0,0,0,4,1]]
    np.savetxt(path/'geom_groups.dat',groups)
    for typ in (0,1):
        p=path/f'type{typ}_vdos.out'
        with p.open('w') as f:
            f.write(f'# compute_interface_dos_vdos version 2\n# num_omega 3 dt_ps 1 nyquist_rad_ps {np.pi} selected_type {typ} bins [0,2)\n')
            for block in range(blocks):
                for b in (0,1):
                    for direction in 'xyz':
                        for omega in (0,np.pi/2,np.pi):
                            value=scale if b==0 else np.nan
                            f.write(f'{block} {2*block+1} {2*block+2} 2 2 {b} {typ} {direction} {omega} {value} {value} {value} {value}\n')


class VdosTest(unittest.TestCase):
    def test_chunk_grid_and_truncation(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'drive'; fixture(path,1,86)
            v.read_run(path,0,2,[0,.5])
            file=path/'type0_vdos.out'; lines=file.read_text().splitlines()
            index=2+512*3+1
            fields=lines[index].split(); fields[8]=str(np.pi/3); lines[index]=' '.join(fields)
            file.write_text('\n'.join(lines)+'\n')
            with self.assertRaisesRegex(ValueError,'grid'): v.read_run(path,0,2,[0,.5])
            fields[8]=str(np.pi/2); lines[index]=' '.join(fields)
            file.write_text('\n'.join(lines[:-1])+'\n')
            with self.assertRaisesRegex(ValueError,'truncated'): v.read_run(path,0,2,[0,.5])

    def test_weight_temperature_and_malformed(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td); fixture(d/'drive',2,4); fixture(d/'zero',1,2)
            v.analyze(d/'drive',d/'out',4,2,[0,.25,.5],d/'zero',300,0)
            out=np.genfromtxt(d/'out'/'vdos.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
            r=out[(out['direction']=='x') & (out['type_id']==-1) & (out['band_high_THz']=='Nyquist')][0]
            self.assertAlmostEqual(r['kinetic_energy_eV'],8*v.C)
            self.assertAlmostEqual(r['T_band_K'],600)
            self.assertTrue(np.all(out['bin']==0))
            r=out[(out['direction']=='sum') & (out['type_id']==-1) & (out['band_high_THz']=='Nyquist')][0]
            self.assertAlmostEqual(r['kinetic_energy_eV'],24*v.C)
            self.assertAlmostEqual(r['T_band_K'],600)
            with self.assertRaises(FileExistsError): v.analyze(d/'drive',d/'out',0,2,[0,.5])
            fixture(d/'zero_nonpositive',0,2)
            v.analyze(d/'drive',d/'bad_ratio',0,2,[0,.5],d/'zero_nonpositive',300)
            bad=np.genfromtxt(d/'bad_ratio'/'vdos.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
            self.assertTrue(np.all(bad['status']=='nonpositive_zero'))
            geom_path=d/'zero'/'geom_geometry.json'; geom=json.loads(geom_path.read_text())
            geom['pbc']=[1,1,1]; geom_path.write_text(json.dumps(geom))
            with self.assertRaisesRegex(ValueError,'geometry'): v.analyze(d/'drive',d/'mismatch',0,2,[0,.5],d/'zero',300)
            geom['pbc']=[1,1,0]; geom_path.write_text(json.dumps(geom))
            (d/'zero'/'type1_vdos.out').unlink()
            with self.assertRaisesRegex(ValueError,'all active types'): v.read_run(d/'zero',0,2,[0,.5])
            group=np.loadtxt(d/'drive'/'geom_groups.dat'); group[1,9]=3; np.savetxt(d/'drive'/'geom_groups.dat',group)
            with self.assertRaisesRegex(ValueError,'mixed masses'): v.read_run(d/'drive',0,2,[0,.5])

if __name__=='__main__': unittest.main()
