"""Run in a fresh scratch directory: python check.py GPUMD MODEL stage."""
from pathlib import Path
import sys, shutil, subprocess, time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from read_slab_nmd import read, sed, sed_all, spatial_flux

exe, model = map(lambda p: Path(p).resolve(),sys.argv[1:3])
stage=sys.argv[3]
a=5.66

def setup(name,nz=16,n=4,pure=False,lat=a,opened=False):
    p=Path(name)
    p.mkdir()
    shutil.copy(model,p/'nep.txt')
    xyz=[]
    for k in range(nz):
        for x,y,z in [(0,0,0),(.5,.5,0),(0,.5,.5),(.5,0,.5)]:
            for i in range(n):
                for j in range(n):
                    for s in [0,.25]:
                        el='As' if s else 'Al' if pure or k<nz//2 else 'Ga'
                        g=1 if k<2 else 2 if k>=nz-2 else 0
                        if opened and k in (0,nz-1): g=3
                        xyz.append(f'{el} {(i+x+s)*lat} {(j+y+s)*lat} {(k+z+s+.125)*lat} {g} {int(k>=nz//2)}')
    pbc='T T F' if opened else 'T T T'
    (p/'model.xyz').write_text(f'{len(xyz)}\nLattice="{n*lat} 0 0 0 {n*lat} 0 0 0 {nz*lat}" pbc="{pbc}" Properties=species:S:1:pos:R:3:group:I:2\n'+'\n'.join(xyz)+'\n')
    (p/'geometry.in').write_text(f'axis z\nbin_width_A {lat}\ninterfaces 1 {lat*nz/2}\nmaterial_group 1\nbath_groups 0 1 2\n')
    (p/'slabs').write_text(f'left 0 {nz*lat/2}\nright {nz*lat/2} {nz*lat}\n')
    (p/'q').write_text('units invA\n'+''.join(f'0 0 {4*np.pi*i/(nz*lat)}\n' for i in range(1,7)))
    return p

def run(p,lines,binary=exe,seed=112):
    (p/'run.in').write_text(f'potential nep.txt\nvelocity 300 seed {seed}\ntime_step 1\n'+lines+'\n')
    start=time.perf_counter()
    result=subprocess.run([binary],cwd=p,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (p/'log').write_text(result.stdout)
    assert not result.returncode,result.stdout[-1200:]
    return time.perf_counter()-start

nmd='compute_slab_nmd 10 slabs q ref_file model.xyz flush_frames 37 prefix nm'
warm='ensemble nvt_lan 300 300 100\nrun 1500\n'
heat='ensemble heat_lan 300 100 20 1 2\ninterface_geometry geometry.in geo\n'
shc='compute_interface_shc 10 25 100 101 150 1.5 shc'
if stage=='ensemble':
    values=[]
    for seed in range(112,120):
        p=setup('eq'+str(seed),pure=True)
        run(p,warm+'ensemble nve\n'+nmd+'\ndump_thermo 10\ndump_xyz 100 ref.xyz velocity precision double\nrun 6000',seed=seed)
        m,steps,v=read(p/'nm')
        f,s=sed(v,10)
        lines=(p/'ref.xyz').read_text().splitlines()
        vel=np.array([l.split()[-3:] for i,l in enumerate(lines) if i%2050>=2],float).reshape(60,2,512,2,3)
        mass=np.array([k['mass'] for k in m['species']])
        real=(vel**2).mean(axis=(0,2))*mass[None,:,None]*1e6
        np.testing.assert_allclose(s.sum(0),np.mean(abs(v)**2,axis=0),rtol=1e-12)
        values.append((s/real[:,:,None,:]).mean(axis=(1,2,4)))
    spectra=np.array(values)
    q=spectra.sum(1)
    print('q ratios / SE',q.mean(0),q.std(0,ddof=1)/np.sqrt(len(q)))
    positive=spectra[:,1:300].mean(2)
    negative=spectra[:,-1:-300:-1].mean(2)
    peak=(positive+negative).mean(0).argmax()
    print('mean, +/- ratio, peak THz, peak +/- ratio',q.mean(),positive.sum()/negative.sum(),
          f[peak+1],positive[:,peak].sum()/negative[:,peak].sum())
    assert np.all(abs(q.mean(0)-1)<3*q.std(0,ddof=1)/np.sqrt(len(q)))
    paired=positive.sum(1)-negative.sum(1)
    assert abs(paired.mean())<3*paired.std(ddof=1)/np.sqrt(len(q))
    np.save('spectra.npy',spectra)
if stage=='p0':
    sample = np.arange(48).reshape(8, 2, 3) + 1j * np.arange(48, 96).reshape(8, 2, 3)
    _, full = sed_all(sample, 10, channel_block=2)
    np.testing.assert_allclose(full.sum(axis=0), np.mean(abs(sample)**2, axis=0), rtol=1e-12)
    np.testing.assert_allclose(full, sed(sample, 10)[1])
    _, segmented = sed_all(sample, 10, chunk_frames=4, channel_block=2)
    np.testing.assert_allclose(segmented.sum(axis=0), np.mean(abs(sample)**2, axis=0), rtol=1e-12)
    try:
        sed_all(sample, 10, chunk_frames=3)
        raise AssertionError('nondivisible chunk_frames accepted')
    except ValueError:
        pass
    z=np.arange(64)
    for sign in (1,-1):
        wave=np.cos(2*np.pi*(z[None,:]/64-sign*7*z[:,None]/64))
        f,power=sed(wave @ np.exp(-2j*np.pi*z/64)/8,1000/64)
        assert f[power.argmax()]==sign*7
        print('wave peak THz',f[power.argmax()])
    p=setup('eq',pure=True)
    run(p,warm+'ensemble nve\n'+nmd+'\ndump_thermo 10\ndump_xyz 100 ref.xyz velocity precision double\nrun 6000')
    m,steps,v=read(p/'nm')
    assert len(steps)==600 and read(p/'nm','u')[2].shape==v.shape
    f,s=sed(v,10)
    var=np.mean(abs(v)**2,axis=0)
    np.testing.assert_allclose(s.sum(axis=0),var,rtol=1e-12)
    T=np.loadtxt(p/'thermo.out')[:,0].mean()
    # Independent atom velocities are exported only in this small verification case.
    lines=(p/'ref.xyz').read_text().splitlines()
    mass=np.array([m['species'][k]['mass'] for k in (0,1)])
    vel=np.array([l.split()[-3:] for i,l in enumerate(lines) if i%2050>=2],float).reshape(60,2,512,2,3)
    real=(vel**2).mean(axis=(0,2))*mass[None,:,None]*1e6
    ratio=var/real[:,:,None,:]
    print('real-space component temperatures',real*(10.18051/1000)**2/8.617343e-5)
    print('Parseval max absolute residual',np.max(abs(s.sum(axis=0)-var)))
    print('T, normalized energy by q, mean, +/-',T,ratio.mean(axis=(0,1,3)),ratio.mean(),s[f>0].sum()/s[f<0].sum())
    assert .7<ratio.mean()<1.3 and .65<s[f>0].sum()/s[f<0].sum()<1.5
if stage=='p1a':
    p=setup('pol')
    with (p/'geometry.in').open('a') as geometry:
        geometry.write('sampling_planes 3 33.96 45.28 56.6\n')
    run(p,warm+heat+shc+' split_polarization 1\nrun 2000')
    raw=np.loadtxt(p/'shc_shc_correlation.out')
    split=np.loadtxt(p/'shc_pol.out',dtype=str,skiprows=1)
    k=split[split[:,0]=='K',1:].astype(float)
    assert np.array_equal(raw[:,:3],k[:,:3])
    err=abs(raw[:,4]-k[:,4]-k[:,5]).max()/abs(raw[:,4]).max()
    print('relative polarization residual',err)
    assert err<1e-12
    spectra=np.loadtxt(p/'shc_shc_blocks.out')
    s=split[split[:,0]=='S',1:].astype(float)
    assert len(s)==2*3*101 and np.array_equal(spectra[:,[0,4]],s[:,:2])
    np.testing.assert_allclose(spectra[:,5],s[:,3])
    err=abs(spectra[:,-1]-s[:,4]-s[:,5]).max()/abs(spectra[:,-1]).max()
    print('relative spectrum residual',err)
    assert err<1e-9
profile='compute_interface_profile 10 100 yes profile.out'
fields=profile+' stress 1\ncompute_local_flux_series 10 4 22.64 67.92 31'
if stage=='profile_guard':
    ensembles = {
        'heat_lan': 'ensemble heat_lan 300 100 60 1 2',
        'profile_lan': 'ensemble heat_profile lan 100 linear 0 330 90.56 270 seed 112',
        'profile_csvr': 'ensemble heat_profile csvr 100 linear 0 330 90.56 270 seed 112',
    }
    for name, ensemble in ensembles.items():
        energies = []
        for stress in (False, True):
            p = setup(f'{name}_{int(stress)}', opened=True)
            run(p, 'fix 3\n' + ensemble + '\ninterface_geometry geometry.in geo\n'
                + 'compute_interface_profile 1 1 yes profile.out'
                + (' stress 1' if stress else '') + '\nrun 6', seed=112)
            rows = np.loadtxt(p/'profile.out', ndmin=2)
            steps = np.unique(rows[:, 0])
            assert len(steps) == 6 and np.isfinite(rows[:, 12]).all()
            energies.append(np.array([rows[rows[:, 0] == step, 12].sum() for step in steps]))
        assert np.ptp(energies[0]) > 1e-6
        np.testing.assert_allclose(energies[1], energies[0], rtol=0, atol=.003)
        print(name, 'profile PE stress comparison PASS', flush=True)
if stage in ('p1b','extended'):
    p=setup('stress',pure=True,lat=5.6641)
    run(p,warm+'ensemble nve\ninterface_geometry geometry.in geo\n'+fields+'\ndump_thermo 10\nrun 5000')
    stress=np.loadtxt(p/'interface_stress.out')
    pressure=np.loadtxt(p/'thermo.out')[:,3:6]
    print('mean stress, max bin mean',stress[:,-3:].mean(0),abs(stress[:,-3:].reshape(5,16,3).mean(0)).max())
    print('stress + pressure',stress[:,-3:].mean(0)+pressure.mean(0))
    np.testing.assert_allclose(stress[:,-3:].mean(0),-pressure.mean(0),atol=1e-8)
    assert abs(stress[:,-3:].reshape(5,16,3).mean(0)).max()<.1
    p=setup('drive',opened=True)
    drive='fix 3\nensemble heat_lan 300 100 60 1 2\n'
    pre,steps=(20000,60000) if stage=='extended' else (5000,10000)
    run(p,'fix 3\n'+warm+drive+f'run {pre}\n'+drive+'interface_geometry geometry.in geo\n'+fields+'\n'+shc+f'\nrun {steps}')
    m,t,j=read(p/'local_flux_series','flux')
    data=np.loadtxt(p/'shc_plane_flux.out')
    assert np.isfinite(spatial_flux(j)).all() and len(t)==steps//10
    cov=np.cov(j.sum(-1),rowvar=False,bias=True)
    np.testing.assert_allclose(spatial_flux(j),[np.diag(cov,i).mean() for i in range(4)])
    slopes=np.polyfit(data[:,1],data[:,5:7],1)[0]
    if stage=='extended':
        series=np.column_stack((j.sum(-1),data[:,4]/1e9))
        bath=np.diff(data[:,5:7],axis=0,prepend=np.zeros((1,2)))*1.602176634e4/(4*a)**2/.01
        blocks=np.column_stack((series,-bath[:,0],bath[:,1])).reshape(12,500,-1).mean(1)
        print('12 x 5 ps means and SE',blocks.mean(0),blocks.std(0,ddof=1)/np.sqrt(12))
        diff=blocks[:,:4].mean(1)-blocks[:,4]
        print('local-plane mean and SE',diff.mean(),diff.std(ddof=1)/np.sqrt(12))
        assert abs(diff.mean()) < 3*diff.std(ddof=1)/np.sqrt(12)
        for bath_flux in blocks[:,5:].T:
            diff=blocks[:,:4].mean(1)-bath_flux
            assert abs(diff.mean()) < 3*diff.std(ddof=1)/np.sqrt(12)
    print('flux GW/m2 by coarse bin, mean plane, hot/cold per area',j.sum(-1).mean(0),data[:,4].mean()/1e9,slopes*1.602176634e4/(4*a)**2)
dos='compute_interface_dos 10 25 100 101 150 2 14 -1 dos'
aligned=dos+' interface_aligned 45.28 22.64 2.83 11.32'
if stage=='p1c':
    p=setup('aligned')
    run(p,heat+aligned+'\nrun 2000')
    comp=np.loadtxt(p/'dos_composition.out')
    print('bin count, mixed, ratio range',len(comp),sum(comp[:,7]!=1),comp[:,8].min(),comp[:,8].max())
    assert np.all(comp[:,7:]==1) and np.all((comp[:,1]>=45.28)|(comp[:,2]<=45.28))
    vac=np.loadtxt(p/'dos_vacf.out',usecols=(0,8,10))
    assert set(vac[:,0])=={0,1} and np.ptp(vac[vac[:,1]==0,2])>0
if stage=='legacy':
    old='ensemble nve\ninterface_geometry geometry.in geo\n'+profile+'\n'+dos+'\n'+shc+'\nrun 1000'
    for folder,binary in [('original',exe.parents[1]/'baseline'),('repeat',exe.parents[1]/'baseline'),('current',exe)]:
        run(setup(folder),old,binary)
    for f in Path('original').glob('*.out'):
        if not f.name.startswith(('dos_', 'shc_', 'profile.')): continue
        new=Path('current')/f.name
        assert [l for l in f.read_text().splitlines() if l.startswith('#')]==[l for l in new.read_text().splitlines() if l.startswith('#')]
        def values(path):
            return np.array([[float(x) if x not in ['x','y','z'] else ord(x) for x in l.split()] for l in path.read_text().splitlines() if l.strip() and not l.startswith('#')])
        u,v,w=values(f),values(new),values(Path('repeat')/f.name)
        assert u.shape==v.shape and np.array_equal(np.isfinite(u),np.isfinite(v))
        noise=np.nanmax(abs(u-w))/np.nanmax(abs(u))
        error=np.nanmax(abs(u-v))/np.nanmax(abs(u))
        print(f.name,u.shape,'relative diff, baseline repeat',error,noise)
        assert error<5e-5 and error<max(10*noise,1e-9)
if stage=='perf':
    import re
    nz=177
    timings=[]
    for i,on in enumerate([False,True,True,False]):
        p=setup('perf'+str(i),nz=nz,n=8)
        (p/'slabs').write_text('a 250 350\nb 380 480\nc 530 630\nd 660 760\n')
        (p/'q').write_text(''.join(f'0 0 {2*np.pi*k/100}\n' for k in range(1,61)))
        lines=heat+profile+(' stress 1' if on else '')+'\n'+shc+(' split_polarization 1' if on else '')
        lines+='\n'+dos.replace('2 14','2 175')+(' interface_aligned 498.08 22.64 5.66 11.32' if on else '')
        if on: lines+='\n'+nmd+'\ncompute_local_flux_series 10 32 40 960'
        elapsed=run(p,lines+'\nrun 1000')
        log=(p/'log').read_text()
        def metric(label):
            match = re.search(re.escape(label) + r' = ([.0-9e+-]+) second', log)
            if not match:
                raise ValueError('Missing timing in GPUMD log: ' + label)
            return float(match[1])
        values = np.array([elapsed, metric('Time used for this run'),
                           metric('Post-run time'), metric('Total time including post_run')])
        timings.append(values)
        print('on', on, 'wall/MD/post/total seconds', *values, flush=True)
    timings = np.array(timings)
    off = timings[[0, 3]].mean(axis=0)
    on = timings[[1, 2]].mean(axis=0)
    print('average off wall/MD/post/total seconds', *off)
    print('average on wall/MD/post/total seconds', *on)
    print('paired total increments seconds and percent',
          timings[1, 3] - timings[0, 3], 100 * (timings[1, 3] / timings[0, 3] - 1),
          timings[2, 3] - timings[3, 3], 100 * (timings[2, 3] / timings[3, 3] - 1))
    print('average total increment percent', 100 * (on[3] / off[3] - 1))
    assert on[3] < 1.15 * off[3]
if stage=='p2':
    import json
    p=setup('slab')
    run(p,'ensemble nve\n'+nmd+'\ncompute_local_flux_series 10 4 22.64 67.92\n'
        'dump_interface_slab 10 42 48 prefix micro flush_frames 3\n'
        'dump_xyz 10 verify.xyz velocity force virial precision double\nrun 50')
    m=json.loads((p/'micro_meta.json').read_text())
    ids=np.array(m['atom_ids'])
    np.testing.assert_array_equal(np.fromfile(p/'micro_steps.bin','i8'),np.arange(10,51,10))
    raw=np.memmap(p/'micro.bin',dtype='f4',mode='r',shape=(5,len(ids),9))
    v=read(p/'nm')[2]
    u=read(p/'nm','u')[2]
    other=setup('auto')
    run(other,'ensemble nve\ncompute_slab_nmd 10 slabs q output_u 0 prefix initial\nrun 50')
    auto,_,v0=read(other/'initial')
    assert auto['ref_mode']=='initial' and not (other/'initial_u.bin').exists()
    np.testing.assert_allclose(v0,v,atol=1e-4,rtol=1e-5)
    mf,_,flux=read(p/'local_flux_series','flux')
    lines=(p/'verify.xyz').read_text().splitlines()
    initial=(p/'model.xyz').read_text().splitlines()[2:]
    n=len(initial)
    pos=np.array([l.split()[1:4] for l in initial],float)
    mask=np.array([l.startswith('Al ') for l in initial])
    w=np.sqrt(26.9815385/mask.sum())*np.exp(-1j*4*np.pi*pos[mask,2]/(16*a))
    for t in range(5):
        rows=lines[t*(n+2)+2:(t+1)*(n+2)]
        values=np.array([l.split()[1:] for l in rows],float)
        vel=values[:,3:6]*1000
        expected=np.column_stack([values[:,:3],vel,values[:,6:9]])
        np.testing.assert_allclose(raw[t],expected[ids],atol=1e-6,rtol=1e-6)
        np.testing.assert_allclose(v[t,0,0,0],w@vel[mask],rtol=1e-5,atol=1e-5)
        delta=values[:,:3]-pos
        L=np.array([4*a,4*a,16*a])
        delta-=np.rint(delta/L)*L
        np.testing.assert_allclose(u[t,0,0,0],w@delta[mask],rtol=1e-5,atol=1e-5)
        j=values[:,-3:]*values[:,3:6]*10.18051
        for k,(lo,hi) in enumerate(zip(mf['edges_A'],mf['edges_A'][1:])):
            f=j[(pos[:,2]>=lo)&(pos[:,2]<hi)].sum(axis=0)*mf['Wv_to_GW_m2']
            np.testing.assert_allclose(flux[t,k],[f[0]+f[1],f[2]],atol=1e-7)
    print('verified micro atoms',len(ids),'frames',len(raw),'and GPU vs offline NMD/flux')
if stage in ('batch','wpe'):
    for backend,compact in ((b,c) for b in (('native',) if stage=='batch' else ('wpe','default')) for c in (False,True)):
        p=Path(('' if stage=='batch' else backend+'_')+('compact' if compact else 'text'))
        p.mkdir()
        shutil.copy(model,p/'nep.txt')
        for i in range(2): setup(p/f'case{i}')
        header='nvt_batch 2 .'+(' '+backend if backend!='default' else '')+'\npotential nep.txt\nvelocity 300 seed 112\ntime_step 1\n'
        config=heat.replace('interface_geometry',('nemd_output compact 1\n' if compact else '')+'interface_geometry')
        (p/'run.in').write_text(header+config+fields+'\n'+aligned+'\n'+shc+' split_polarization 1\n'+nmd+
            '\ndump_interface_slab 20 42 48 prefix micro flush_frames 4\nrun 1000\n')
        r=subprocess.run([exe],cwd=p,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (p/'log').write_text(r.stdout)
        assert r.returncode==0,r.stdout[-1200:]
        if stage=='wpe':
            assert 'requesting 2 WPE PIMD force lanes' in r.stdout
            assert 'using native GPUMD batch force evaluation' not in r.stdout
        for case in p.glob('case*'):
            assert len(read(case/'nm')[1])==100
            assert (case/'micro.bin').stat().st_size==50*128*36
            assert np.isfinite(np.loadtxt(case/'interface_stress.out')).all()
            assert np.loadtxt(case/'dos_composition.out')[:,7].min()==1
            pol=np.loadtxt(case/'shc_pol.out',dtype=str,skiprows=1)
            assert len(pol)==150 and np.all(pol[:49,5:].astype(float).std(axis=0)>0)
            if not compact:
                total=np.loadtxt(case/'shc_shc_correlation.out')[:,4]
                assert abs(pol[:49,5:].astype(float).sum(1)-total).max()<1e-12*abs(total).max()
            assert read(case/'local_flux_series','flux')[2].std()>0
        print(stage,backend,'compact',compact,'PASS')
    p=Path('short')
    p.mkdir()
    shutil.copy(model,p/'nep.txt')
    for i in range(2): setup(p/f'case{i}')
    short='nvt_batch 2 . {}\npotential nep.txt\nvelocity 300 seed 112\ntime_step 1\n'+heat+'run 1\n'
    if stage=='batch':
        (p/'run.in').write_text(short.format('wpe'))
        r=subprocess.run([exe],cwd=p,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        assert r.returncode!=0 and 'nvt_batch wpe requires a WPE build' in r.stdout,r.stdout[-1200:]
        print('batch standard rejects wpe PASS')
    else:
        (p/'run.in').write_text(short.format('native'))
        r=subprocess.run([exe],cwd=p,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        assert r.returncode==0 and 'using native GPUMD batch force evaluation' in r.stdout,r.stdout[-1200:]
        assert 'requesting 2 WPE PIMD force lanes' not in r.stdout
        print('wpe explicit native PASS')
        p=Path('mixed')
        p.mkdir()
        shutil.copy(model,p/'nep.txt')
        for i in range(2): setup(p/f'case{i}')
        xyz=p/'case1'/'model.xyz'
        original=xyz.read_text()
        xyz.write_text(original.replace(f'Lattice="{4*a} 0 0 0',f'Lattice="{4*a+0.1} 0 0 0',1))
        (p/'run.in').write_text(short.format('wpe'))
        r=subprocess.run([exe],cwd=p,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        assert r.returncode!=0 and 'Use width 1 or native for mixed inputs' in r.stdout,r.stdout[-1200:]
        print('wpe mixed cells rejected PASS')
