"""1034. Personal growth slopes and changes from predicted geometry at three time scales."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_inheritance as parent
from scripts import systems_division_robust as robust
from scripts import systems_division_renewal as b
from scripts import systems_division_trajectories as geometry
from scripts.systems_division_memory import store_npz
from scripts.systems_division_history import save
from scripts.repeat_live_observation import images

HOME = b.BASE/'2026-12-19-systems-division-growthclock'
PLAN = '1c11e8f0c0ec381331568a52e2dae37cd96ec81a88d95b7dc7a70b84f5b9edb2'
PRIOR = 'dbde8d3fdd10d3af3429c4692ffc3c7850a044fecbe2a55d54a791fe78a26cb2'
SCORES = '26b21b617997e5ad6d55a3079dbbc59c997e0ecd41ab87fee4b8ae41957cd3fb'
FITS = ('short','flat','minimal','area','shape','departure','slow','average','joint')
MODES = (*FITS[:-1],'rotate','half','joint')
NAMES = tuple('growthclock_'+mode for mode in MODES)


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_growthclock_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = json.loads(b.checked(parent.HOME/'issued.json',PRIOR).read_text())
    assert old['prior']==parent.PRIOR
    return old


def trace(obs,edges,rate,keys,clocks):
    # A track only continues if both the earlier and later detections agree.
    positions = {row[1]:j for j,row in enumerate(obs)}
    children,parents = defaultdict(set),defaultdict(set)
    for a,c in edges:
        if a not in positions or c not in positions:
            continue
        i,j = positions[a],positions[c]
        if obs[i][0]>obs[j][0]:
            i,j = j,i
        if obs[j][0]==obs[i][0]+1:
            parents[j].add(i)
            children[i].add(j)
    prev = np.full(len(obs)+1,-1,int)
    for i,group in children.items():
        if len(group)==1:
            j = next(iter(group))
            if len(parents[j])==1:
                prev[j] = i
    frames = np.asarray([o[0] for o in obs])
    shapes = np.log(np.array([o[4:6] for o in obs],float))
    raw = np.zeros((len(keys),97,2))
    ix = np.array([positions[key] for key in keys],int)
    when,age = np.asarray(clocks).T
    np.testing.assert_equal(frames[ix],when*rate)
    for tick in range(48*rate+1):
        active = ix>=0
        np.testing.assert_equal(active,age*rate>=tick)
        if tick%(rate//2)==0:
            raw[active,2*tick//rate] = shapes[ix[active]]
        if not active.any():
            break
        ix = prev[ix]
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
    raw = np.full((len(x),97,2),np.nan)
    for field,obs,edges in groups:
        rows = np.flatnonzero(f==field)
        assert len(rows) and np.isnan(raw[rows]).all()
        raw[rows] = trace(obs,edges,rate,keys[rows],x[rows,:2])
        early = rows[x[rows,0]<=48]
        short = trace([r for r in obs if r[0]<=48*rate],edges,rate,keys[early],x[early,:2])
        np.testing.assert_equal(raw[early],short)
    assert np.isfinite(raw).all()
    np.testing.assert_allclose(raw[:,0],x[:,15:17],atol=2.e-6,rtol=2.e-6)
    np.testing.assert_allclose(raw[:,0]-raw[:,1],x[:,17:19],atol=2.e-6,rtol=2.e-6)
    return raw


def posterior(raw,n,k,flat=False):
    """Recent departures from a linear trend, accounting for estimation error."""
    count = (n-k)[:,None]
    assert count.min()>=1
    j = np.arange(k,raw.shape[1])
    keep = j[None,:]<n[:,None]
    # The times form a regular half-hour grid. Their centered sums are analytic.
    centered = ((count-1)/2-(j-k))/2
    distance = n[:,None]/4
    ss = count*(count**2-1)/48
    precision = ss+25 if not flat else np.full_like(ss,np.inf)
    older = (raw[:,k:]-raw[:,:1])*keep[:,:,None]
    level = older.sum(1)/count
    slope = np.einsum('ij,ijk->ik',centered,older)/precision
    recent = raw[:,:k].mean(1)-raw[:,0]
    err = recent-level-distance*slope
    shift = err/(.15*np.sqrt(1/k+1/count+distance**2/precision))
    residual = ((older-level[:,None,:]-slope[:,None,:]*centered[:,:,None])*keep[:,:,None])
    noise = np.log1p(np.einsum('ijk,ijk->ik',residual,residual)/count/.15**2)
    return np.stack((shift,slope/.03,noise),axis=1).clip(-4,4)


def design(raw,n,p,mode):
    width = {'minimal':5,'short':17}.get(mode,97)
    cols = {'area':[0],'shape':[1]}.get(mode,[0,1])
    blocks = []
    for k in (1,2,4):
        stats = posterior(raw[:,:width],np.minimum(n,width),k,mode=='flat')
        shift = stats[:,0,cols]
        if mode!='slow':
            blocks.extend([shift,np.abs(shift)])
            if len(cols)==2:
                blocks.append(shift[:,0]*shift[:,1]/4)
        if mode!='departure':
            blocks.append(stats[:,1:,cols].reshape(len(p),-1))
    u = np.column_stack(blocks)
    return (p*(1-p))[:,None]*np.column_stack((u,u*((p-.1)/(p+.1))[:,None]))


def features(raw,n,p,mode):
    # Bound temporary storage while using the same direct calculation in each batch.
    return np.vstack([design(raw[j:j+4096],n[j:j+4096],p[j:j+4096],mode)
                      for j in range(0,len(n),4096)])


def issue(pin):
    old = freeze(pin)
    paths = parent.freeze(old['lock'])
    panels,files,stats,query = {},{},{},{}
    for site in b.SITES:
        x,f,p,y,anchor,ids = parent.inputs(site,paths)
        raw = measurements(site,x,f,ids['key'])
        n = len(y)
        count = np.minimum((x[:,1]*2).astype(int)+1,97)
        assert count.min()>=5
        stamp = store_npz(HOME/(site+'_measurements.npz'),raw=raw,count=count)
        files[site] = dict(measurements=stamp,queries=len(anchor),pilot=n,
                           longer_than_eight=[int((z>17).sum()) for z in (count[:n],count[n:])])
        print(site,files[site],flush=True)
        panels[site] = (anchor,ids)
        query[site] = {}
        for mode in FITS:
            if mode=='average':
                continue
            matrix = features(raw,count,p,mode)
            stats.setdefault(mode,[]).append(robust.summarize(matrix[:n],y,f[:n],x[:n,0],'cool'))
            query[site][mode] = matrix[n:].copy()
            del matrix
        del raw
        print(site,'designs complete',flush=True)
    fits,gaps = {},{}
    for mode in FITS:
        key = 'joint' if mode=='average' else mode
        beta,err = robust.fit(stats[key],'average' if mode=='average' else 'cool')
        fits['coef_'+mode],gaps[mode] = beta,err
    for site,(a,ids) in panels.items():
        delta = {k:query[site]['joint' if k=='average' else k]@fits['coef_'+k] for k in FITS}
        shift = delta['joint']
        rotated = shift.copy()
        for ix in images(ids['field'],ids['hour']):
            rotated[ix] = np.roll(shift[ix],1)
        delta.update(rotate=rotated,half=.5*shift)
        pred = np.clip(a[:,None]+np.column_stack([delta[k] for k in MODES]),0.,1.)
        assert np.isfinite(pred).all()
        files[site]['file'] = store_npz(HOME/(site+'.npz'),pred=pred,names=NAMES,**ids,**fits)
    freeze(pin)
    note = dict(study=1034,sites=files,names=NAMES,lock=pin,prior=PRIOR,plan=PLAN,gradient=gaps)
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])

