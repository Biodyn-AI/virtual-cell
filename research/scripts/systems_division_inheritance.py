"""1030. Compare each cell with its mother's own pre-split history."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_paths as parent
from scripts import systems_division_robust as robust
from scripts import systems_division_renewal as b
from scripts import systems_division_trajectories as geometry
from scripts.systems_division_memory import store_npz
from scripts.systems_division_history import save
from scripts.systems_division_pilot import previous
from scripts.repeat_live_observation import images

HOME = b.BASE/'2026-12-19-systems-division-inheritance'
PLAN = '4b37c2c4b354a0ece39b32e6d163cc09f0541b0ae335ed826a526de50cd3372d'
PRIOR = 'c9ac91454a1a4a36e58dfd1fe9e4badfb726fb6968e164c9da1b3f98974798d6'
SCORES = '897948f1faa470619df397db72c4cdc849895149f37e56f709fc2fa171ea96f4'
FITS = ('displaced','mean','levels','changes','near','earlier','average','joint')
MODES = (*FITS[:-1],'rotate','half','reverse','joint')
NAMES = tuple('inheritance_'+mode for mode in MODES)


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_inheritance_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = json.loads(b.checked(parent.HOME/'issued.json',PRIOR).read_text())
    assert old['prior']==parent.PRIOR
    return old


def trace(obs,edges,rate,keys,clocks):
    # Edges are recorded on both clocks. A mother ends one native step before birth.
    values = {row[1]:row for row in obs}
    children,parents = defaultdict(list),defaultdict(list)
    for a,c in set(edges):
        if a not in values or c not in values:
            continue
        if values[a][0]>values[c][0]:
            a,c = c,a
        if values[c][0]==values[a][0]+1:
            parents[c].append(a)
            children[a].append(c)
    back,mother = {},{}
    for a,group in children.items():
        if all(len(parents[k])==1 for k in group):
            if len(group)==1:
                back[group[0]] = a
            elif len(group)==2:
                for k in group:
                    mother[k] = a
    first = {}
    for row in sorted(obs,key=lambda r:r[0]):
        k = row[1]
        first[k] = first[back[k]] if k in back else k
    step = rate//2
    raw = np.zeros((len(keys),9,3,4),dtype=np.float64)
    def path(k,length):
        chain = []
        for _ in range(length):
            if k is None:
                return None
            chain.append(values[k][2:6])
            k = back.get(k)
        return np.asarray(chain)
    profiles = {}
    for j,key in enumerate(keys):
        origin = first[key]
        frame = values[key][0]
        hour,age,birth = clocks[j]
        assert frame==hour*rate and frame-values[origin][0]==age*rate
        assert (origin in mother)==bool(birth)
        if not birth:
            continue
        k = mother[origin]
        if k not in profiles:
            # Farthest required point is seven hours before birth.
            profiles[k] = path(k,7*rate)
        history = profiles[k]
        if history is None:
            continue
        raw[j,0] = path(key,rate+1)[::step]
        starts = np.r_[1:5,9:13]*step-1
        raw[j,1:] = history[starts[:,None]+step*np.arange(3)]
    return raw


def measurements(site,x,f,query):
    source = json.loads(b.previous('inputs.json').read_text())['panels']['history_'+site]['inputs']
    paths = {Path(path).name:b.checked(b.BASE/path,sha) for path,sha in source.items()}
    pilot = b.load(paths['pilot.npz'])
    hour = pilot['x'][:,0]
    keep = (hour>=24)&(hour%2==0)
    np.testing.assert_equal(pilot['x'][keep],x[:keep.sum()])
    np.testing.assert_equal(pilot['field'][keep],f[:keep.sum()])
    keys = np.concatenate((pilot['key'][keep],query))
    rate = 2 if site=='Granada' else 4
    if rate==2:
        groups = geometry.granada(paths['transient.json'])
    else:
        groups = ((k,*geometry.clemson(paths[f'mdamb_FLD_{k}.xml'])) for k in np.unique(f))
    raw = np.full((len(x),9,3,4),np.nan)
    for field,obs,edges in groups:
        rows = np.flatnonzero(f==field)
        assert len(rows) and np.isnan(raw[rows]).all()
        raw[rows] = trace(obs,edges,rate,keys[rows],x[rows,:3])
        early = rows[x[rows,0]<=48]
        short = trace([r for r in obs if r[0]<=48*rate],edges,rate,keys[early],x[early,:3])
        np.testing.assert_equal(raw[early],short)
    assert np.isfinite(raw).all()
    active = raw[:,0,0,2]>0
    np.testing.assert_allclose(np.log(raw[active,0,0,2:]),x[active,15:17],atol=2.e-6,rtol=2.e-6)
    return raw


def profiles(raw):
    shape = np.log(raw[:,:,:,2:])
    speed = np.linalg.norm(raw[:,:,0,:2]-raw[:,:,2,:2],axis=2)/np.sqrt(raw[:,:,0,2])
    return np.concatenate((shape[:,:,0],shape[:,:,0]-shape[:,:,1],shape[:,:,1]-shape[:,:,2],
                           np.log1p(4*speed)[:,:,None]),axis=2)/np.array([.4,.3,.15,.15,.15,.15,1.])


def design(raw,p,groups,mode):
    active = raw[:,0,0,2]>0
    z = np.zeros((len(p),9,7))
    if active.any():
        z[active] = profiles(raw[active])
    if mode in ('displaced','mean'):
        for rows in groups:
            ix = rows[active[rows]]
            if len(ix)>1:
                a = z[ix,1:]
                z[ix,1:] = np.roll(a,-1,axis=0) if mode=='displaced' else a.mean(0)
    cost = np.clip(z[:,1:]-z[:,:1],-3.,3.)**2/4
    near,past = cost[:,:4],cost[:,4:]
    signed = -near if mode=='near' else -past if mode=='earlier' else past-near
    if mode=='levels':
        signed = signed[:,:,:2]
    elif mode=='changes':
        signed = signed[:,:,2:]
    terms = np.column_stack((signed.reshape(len(p),-1),signed.mean(2)))
    return (p*(1-p))[:,None]*np.column_stack((terms,terms*((p-.1)/(p+.1))[:,None]))


def inputs(site,old):
    name = site+'.npz'
    packet = b.load(b.checked(parent.HOME/name,old['sites'][site]['file']))
    x,f,lag,_,keys = b.inputs(site)
    keep = x[:,0]>=24
    lag = lag[keep[:len(lag)]]
    x,f = x[keep].astype(float),f[keep]
    n = len(lag)
    ids = dict(field=f[n:],hour=x[n:,0],birth=x[n:,2],key=keys)
    for k,r in ids.items():
        np.testing.assert_equal(packet[k],r)
    np.testing.assert_equal(packet['names'],parent.NAMES)
    phase = b.load(previous(name))['phase'].astype(float)
    assert len(phase)==len(x) and x[:n,0].max()==46 and x[n:,0].min()==48
    return x,f,phase,(lag>0)-phase[:n],packet['pred'][:,3],ids


def issue(pin):
    old = freeze(pin)
    summary,panels,shifts,files = {},{},{},{}
    for site in b.SITES:
        x,f,p,y,anchor,ids = inputs(site,old)
        raw = measurements(site,x,f,ids['key'])
        n = len(y)
        valid = raw[:,0,0,2]>0
        stamp = store_npz(HOME/(site+'_measurements.npz'),raw=raw)
        files[site] = dict(measurements=stamp,queries=len(anchor),pilot=n,
                           available=[int(valid[:n].sum()),int(valid[n:].sum())])
        print(site,files[site],flush=True)
        panels[site] = (x[:,0],f,p,y,anchor,ids)
        summary[site] = (raw,images(f,x[:,0]))
        shifts[site] = {}
    fits,gaps = {},{}
    for mode in FITS:
        loss = 'average' if mode=='average' else 'cool'
        stats,query = [],{}
        for site,(h,f,p,y,_,_) in panels.items():
            n = len(y)
            raw,groups = summary[site]
            matrix = design(raw,p,groups,mode)
            stats.append(robust.summarize(matrix[:n],y,f[:n],h[:n],loss))
            query[site] = matrix[n:]
        beta,err = robust.fit(stats,loss)
        fits['coef_'+mode],gaps[mode] = beta,err
        for site in b.SITES:
            shifts[site][mode] = query[site]@beta
        del matrix,query
        print(mode,err,flush=True)
    for site,(_,_,_,y,a,ids) in panels.items():
        delta = shifts[site]
        valid = summary[site][0][len(y):,0,0,2]>0
        shift = delta['joint']
        rotated = shift.copy()
        for rows in images(ids['field'],ids['hour']):
            ix = rows[valid[rows]]
            rotated[ix] = np.roll(shift[ix],1)
        delta.update(rotate=rotated,half=.5*shift,reverse=-shift)
        pred = np.clip(a[:,None]+np.column_stack([delta[k] for k in MODES]),0.,1.)
        assert np.isfinite(pred).all() and (pred[~valid]==a[~valid,None]).all()
        files[site]['file'] = store_npz(HOME/(site+'.npz'),pred=pred,names=NAMES,**ids,**fits)
    freeze(pin)
    note = dict(study=1030,sites=files,names=NAMES,lock=pin,prior=PRIOR,plan=PLAN,gradient=gaps)
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
