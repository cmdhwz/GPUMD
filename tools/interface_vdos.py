"""Mass/count weighted directional second moments from interface VDOS blocks."""
import argparse
import csv
import json
from pathlib import Path
import re
import warnings
import numpy as np

C = 1.0364269656262175e-4
EDGES = (0, 6, 6.5, 7.5, 9, 10.5, 12.5, 25)


def segments(path):
    path = Path(path)
    found = [p for p in path.iterdir() if p.is_dir() and re.fullmatch(r'p\d+', p.name)]
    found.sort(key=lambda p: int(p.name[1:]))
    numbers = [int(p.name[1:]) for p in found]
    if numbers and numbers != list(range(numbers[-1]+1)):
        raise ValueError('missing or duplicate segment number')
    return found or [path]


def header(path):
    lines = []
    with open(path) as f:
        for line in f:
            if not line.startswith('#'):
                break
            lines.append(line)
    return ''.join(lines)


def same_geometry(a, b):
    if a.get('axis') not in ('x', 'y', 'z') or a.get('axis') != b.get('axis'):
        return False
    if a.get('pbc') not in ([0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
                            [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]) or a['pbc'] != b.get('pbc'):
        return False
    if not isinstance(a.get('bin_count'), int) or a['bin_count'] <= 0 or a['bin_count'] != b.get('bin_count'):
        return False
    for key in ('box_matrix_A', 'bin_edges_A', 'interfaces_A', 'sampling_planes_A', 'cross_section_A2'):
        if key not in a or key not in b or np.shape(a[key]) != np.shape(b[key]) or not np.allclose(a[key], b[key], rtol=1e-8, atol=1e-8):
            return False
    return True


def weights(groups, nbin):
    a = np.loadtxt(groups, ndmin=2)
    if a.shape[1] != 11 or not np.all(np.isfinite(a)) or np.any(a[:,9] <= 0):
        raise ValueError('invalid atom groups or masses')
    for col in (0,1,2,3,4,5,10):
        if np.any(a[:,col] != np.floor(a[:,col])) or np.any(a[:,col] < 0):
            raise ValueError('invalid integer group field')
    if len(np.unique(a[:,0])) != len(a) or np.any(a[:,1] >= nbin):
        raise ValueError('duplicate atoms or invalid bins')
    active = a[(a[:,3] == 0) & (a[:,4] == 0) & (a[:,5] == 0)]
    result = {}
    active = active[np.lexsort((active[:,1], active[:,10]))]
    boundaries = np.r_[0, np.flatnonzero((active[1:,1] != active[:-1,1]) |
                                         (active[1:,10] != active[:-1,10]))+1, len(active)]
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if start == end:
            continue
        mass = active[start:end,9]
        if not np.allclose(mass, mass[0], rtol=1e-10, atol=1e-10):
            raise ValueError('mixed masses within bin and type cannot be resolved')
        result[(int(active[start,1]), int(active[start,10]))] = (len(mass), mass[0])
    return result


def band_matrix(x, bands):
    result=[]
    for low, high in bands:
        if low < x[0]-1e-8 or high > x[-1]+1e-8 or low >= high:
            raise ValueError('band outside frequency grid')
        low=max(low,x[0]); high=min(high,x[-1])
        xx=np.r_[low,x[(x>low)&(x<high)],high]
        j=np.clip(np.searchsorted(x,xx,side='right')-1,0,len(x)-2)
        fraction=(xx-x[j])/(x[j+1]-x[j])
        delta=np.diff(xx)
        node=np.r_[delta[0]/2,(delta[:-1]+delta[1:])/2,delta[-1]/2]/np.pi
        result.append(np.bincount(j,weights=node*(1-fraction),minlength=len(x)) + np.bincount(j+1,weights=node*fraction,minlength=len(x)))
    return np.asarray(result)


def read_run(root, skip, batch, edges):
    if not np.isfinite(skip) or not np.isfinite(batch) or skip < 0 or batch <= 0 or skip+batch <= skip or len(edges)<2 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges)<=0):
        raise ValueError('invalid skip, batch or edges')
    bands=[(2*np.pi*a,2*np.pi*b) for a,b in zip(edges[:-1],edges[1:])]
    collected=[]; offset=0.; geometry=None; expected=None; reference_weights=None; global_period=None; signature=None
    for seg in segments(root):
        g=json.loads((seg/'geom_geometry.json').read_text())
        nbin=g['bin_count']; positions=np.asarray(g['bin_edges_A'])
        if not same_geometry(g, signature if signature is not None else g): raise ValueError('geometry metadata changed')
        signature=g
        if len(positions)!=nbin+1 or not np.all(np.diff(positions)>0): raise ValueError('invalid geometry')
        current_weights=weights(seg/'geom_groups.dat',nbin)
        if geometry is not None and (not np.allclose(geometry,positions) or reference_weights != current_weights):
            raise ValueError('geometry or active atom mapping changed')
        geometry=positions; reference_weights=current_weights
        files=sorted(seg.glob('*_vdos.out'))
        if not files: raise ValueError('no VDOS files')
        channels={}; block_times={}; block_keys={}; declared=set()
        for path in files:
            h=header(path)
            match=re.search(r'num_omega\s+(\d+).*?dt_ps\s+([\deE+.-]+).*?nyquist_rad_ps\s+([\deE+.-]+)',h)
            if 'compute_interface_dos_vdos version 2' not in h or not match: raise ValueError('unsupported VDOS header')
            nfreq=int(match[1]); dt=float(match[2]); nyq=float(match[3])
            selection=re.search(r'selected_type\s+(-?\d+)\s+bins\s+\[(\d+),(\d+)\)',h)
            if not selection or int(selection[1])<0: raise ValueError('type-resolved selection required')
            typ0, lo, hi=map(int,selection.groups())
            if not 0<=lo<hi<=nbin: raise ValueError('invalid selected bins')
            selected={(b,t,d) for b,t in reference_weights for d in range(3) if t==typ0 and lo<=b<hi}
            if declared & selected: raise ValueError('overlapping VDOS selections')
            declared |= selected
            if nfreq<2 or dt<=0 or not np.isclose(nyq,np.pi/dt,rtol=1e-8): raise ValueError('invalid Nyquist metadata')
            x=None; matrix=None
            with path.open() as source:
                for _ in h.splitlines():
                    next(source)
                while True:
                    with warnings.catch_warnings():
                        warnings.filterwarnings('ignore', message='loadtxt: input contained no data')
                        warnings.filterwarnings('ignore', message='Input line .* contained no data')
                        a=np.loadtxt(source, ndmin=2, max_rows=nfreq*max(1,min(512,200000//nfreq)),
                                     converters={7:lambda x: {'x':0,'y':1,'z':2}[x.decode() if isinstance(x,bytes) else x]})
                    if not a.size:
                        break
                    if a.shape[1]!=13 or len(a)%nfreq: raise ValueError('truncated VDOS')
                    a=a.reshape(-1,nfreq,13); meta=a[:,:,0:8]
                    if np.any(meta[:,:,6]!=typ0) or np.any(meta[:,:,5]<lo) or np.any(meta[:,:,5]>=hi) or not np.all(meta==meta[:,:1,:]): raise ValueError('inconsistent VDOS rows')
                    if x is None:
                        x=a[0,:,8].copy()
                        if not np.isclose(x[0],0,atol=1e-9) or not np.isclose(x[-1],nyq,rtol=1e-8) or np.any(np.diff(x)<=0): raise ValueError('grid must span zero to Nyquist')
                        matrix=band_matrix(x,bands+[(x[0],x[-1])])
                    if not np.allclose(a[:,:,8],x): raise ValueError('grid must span zero to Nyquist')
                    if not np.all(np.isfinite(a[:,:,:9])): raise ValueError('nonfinite metadata')
                    valid=np.array([(int(row[0,5]),int(row[0,6])) in reference_weights for row in a])
                    if np.any(~np.isfinite(a[valid,:,12])): raise ValueError('nonfinite active spectrum')
                    if not np.allclose(a[valid,:,11],a[valid,:1,11]): raise ValueError('inconsistent exported integral')
                    vals=a[valid,:,12] @ matrix.T
                    if not np.allclose(vals[:,-1],a[valid,0,11],rtol=2e-7,atol=1e-8): raise ValueError('VDOS integral mismatch')
                    for row, value in zip(a[valid,0,:],vals):
                        block, start,end,samples,orig,bin_id,typ,direction=row[:8]
                        ints=[block,samples,orig,bin_id,typ,direction]
                        if any(v != int(v) or v < 0 for v in ints) or direction>2 or samples<=0 or orig!=samples: raise ValueError('invalid VDOS metadata')
                        block,bin_id,typ,direction=map(int,(block,bin_id,typ,direction))
                        period=samples*dt
                        if not np.isclose(start,end-period+dt) or (global_period is not None and not np.isclose(period,global_period)):
                            raise ValueError('inconsistent VDOS block')
                        global_period=period
                        key=(block,bin_id,typ,direction)
                        if key in channels: raise ValueError('duplicate selection')
                        count,mass=reference_weights[(bin_id,typ)]
                        channels[key]=value*(0.5*C*count*mass)
                        block_keys.setdefault(block, set()).add((bin_id,typ,direction))
                        if block in block_times and not np.allclose(block_times[block],(start,end)):
                            raise ValueError('inconsistent block times')
                        block_times[block]=(start,end)
            if x is None: raise ValueError('empty VDOS file')
        keys=set((b,t,d) for _,b,t,d in channels)
        selected_bins={b for b,_,_ in declared}
        required={(b,t,d) for b,t in reference_weights if b in selected_bins for d in range(3)}
        if declared != required: raise ValueError('all active types in selected bins must be covered')
        if keys != declared or not keys or any(block_keys[block] != keys for block in block_times): raise ValueError('incomplete block channels')
        for b,t,d in keys:
            if {(b,t,k) for k in range(3)}-keys: raise ValueError('missing direction')
        if expected is not None and keys!=expected: raise ValueError('selection changed across segments')
        expected=keys
        ids=sorted(block_times)
        if ids!=list(range(len(ids))): raise ValueError('missing VDOS block')
        for block in ids:
            start,end=block_times[block]; global_end=offset+end; global_start=global_end-global_period
            if not np.isclose(global_start,offset+block*global_period): raise ValueError('nonconsecutive VDOS blocks')
            values={}
            for b,t,d in keys:
                values[(b,d,t)] = channels[(block,b,t,d)]
                values.setdefault((b,d,-1),np.zeros(len(bands)+1))
                values[(b,d,-1)] += channels[(block,b,t,d)]
            for b,t in {(b,t) for b,_,t in values}:
                values[(b,3,t)] = sum(values[(b,d,t)] for d in range(3))
            collected.append((global_start,global_end,values))
        offset += block_times[ids[-1]][1]
    result=[]; start=skip
    starts=np.asarray([v[0] for v in collected]); ends=np.asarray([v[1] for v in collected])
    while start+batch<=offset+1e-8:
        left=np.searchsorted(starts,start-1e-8,side='left'); right=np.searchsorted(ends,start+batch+1e-8,side='right')
        selected=collected[left:right]
        if not selected or not np.isclose(selected[0][0],start,atol=1e-8) or not np.isclose(selected[-1][1],start+batch,atol=1e-8) or any(not np.isclose(a[1],b[0]) for a,b in zip(selected,selected[1:])):
            raise ValueError('batch boundaries must match complete VDOS blocks')
        result.append({key:np.mean([v[2][key] for v in selected],axis=0) for key in selected[0][2]})
        next_start=start+batch
        if next_start<=start: raise ValueError('batch cannot advance')
        start=next_start
    if not result: raise ValueError('no complete batches')
    return geometry, result, expected, reference_weights, signature


def mean_se(x):
    a=np.asarray(x); return a.mean(axis=0), a.std(axis=0,ddof=1)/np.sqrt(len(a)) if len(a)>1 else np.full(a.shape[1:],np.nan)


def analyze(run, output, skip, batch, edges, zero=None, temperature=None, zero_skip=0):
    if (zero is None)!=(temperature is None) or temperature is not None and (not np.isfinite(temperature) or temperature<=0): raise ValueError('provide zero and positive temperature together')
    geom, data, keys, weights_, signature=read_run(run,skip,batch,edges)
    if zero:
        zg, zd, zk, zw, zs=read_run(zero,zero_skip,batch,edges)
        if not np.allclose(geom,zg) or keys!=zk or weights_!=zw or not same_geometry(signature,zs): raise ValueError('zero reference selection or geometry differs')
    out=Path(output); out.mkdir()
    with (out/'vdos.csv').open('x',newline='') as f:
        w=csv.writer(f); w.writerow(['bin','z_min_A','z_max_A','direction','type_id','band_low_THz','band_high_THz','kinetic_energy_eV','energy_se_eV','n_batches','zero_energy_eV','zero_se_eV','zero_batches','T_band_K','T_se_K','status'])
        for key in sorted(data[0]):
            b,d,typ=key; m,se=mean_se([v[key] for v in data])
            if zero: zm,zse=mean_se([v[key] for v in zd])
            for i,(lo,hi) in enumerate(list(zip(edges[:-1],edges[1:]))+[(0,'Nyquist')]):
                if zero:
                    status='ok' if zm[i]>0 else 'nonpositive_zero'; temp=temperature*m[i]/zm[i] if zm[i]>0 else np.nan
                    tse=temperature*np.sqrt((se[i]/zm[i])**2+(m[i]*zse[i]/zm[i]**2)**2) if zm[i]>0 else np.nan
                    zvalues=(zm[i],zse[i],len(zd),temp,tse,status)
                else: zvalues=('', '', '', '', '', 'no_reference')
                w.writerow([b,geom[b],geom[b+1],('x','y','z','sum')[d],typ,lo,hi,m[i],se[i],len(data),*zvalues])


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('run'); p.add_argument('output'); p.add_argument('--skip-ps',type=float,default=0); p.add_argument('--batch-ps',type=float,required=True); p.add_argument('--edges-thz',type=float,nargs='+',default=EDGES); p.add_argument('--zero'); p.add_argument('--zero-skip-ps',type=float,default=0); p.add_argument('--temperature-K',type=float)
    a=p.parse_args(); analyze(a.run,a.output,a.skip_ps,a.batch_ps,a.edges_thz,a.zero,a.temperature_K,a.zero_skip_ps)

if __name__=='__main__': main()

