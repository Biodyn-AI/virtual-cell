"""1021. Harmonize image axes, then estimate directional changes shared with neighbors."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_robust as parent
from scripts import systems_division_renewal as b
from scripts import systems_division_trajectories as geometry
from scripts.systems_division_memory import store_npz
from scripts.systems_division_history import save
from scripts.repeat_live_observation import images

HOME = b.BASE/'2026-12-19-systems-division-axes'
PLAN = '7d0021dd4a6d353db6b7a9a843313488553562d92bba12475ce894b8f96f19fd'
PRIOR = '6e91b423d6ca5a4c6e795fc70295000ac1b39f3e7645c04e37cb5146e41280d5'
SCORES = 'e6a1f297dbd89ca4880962e7e6c7f5a7909e889584c9a72fdee2889ee7ddb399'
GRAPHS = ('isotropic','perpendicular','unprojected','direct','joint')
FITS = (*GRAPHS[:-1],'shared','separate','nominal','average','joint')
MODES = (*FITS[:-1],'rotate','half','joint')
NAMES = tuple('axes_'+k for k in MODES)


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_axes_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = json.loads(b.checked(parent.HOME/'issued.json',PRIOR).read_text())
    assert old['prior']==parent.PRIOR
    return old


def measurements(site,x,f,query):
    """Align the past two hours at each decision, never using a future link."""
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
    raw = np.full((len(x),5,5),np.nan)
    for field,obs,edges in groups:
        rows = np.flatnonzero(f==field)
        assert len(rows) and np.isnan(raw[rows]).all()
        h = x[rows,0]
        seq = geometry.history(obs,edges,rate,keys[rows],h)
        early = h<=48
        if early.any():
            short = geometry.history([r for r in obs if r[0]<=48*rate],edges,rate,keys[rows][early],h[early])
            np.testing.assert_equal(seq[early],short)
        shape = np.log(seq[:,:,2:4])
        np.testing.assert_allclose(np.c_[shape[:,0],shape[:,0]-shape[:,1],shape[:,0]-shape[:,-1]],
                                   x[rows,15:21],rtol=1.e-6,atol=1.e-6)
        raw[rows] = seq[:,:,[0,1,2,3,6]]
        raw[rows,:,3] = shape[:,:,1]
    assert np.isfinite(raw).all() and (raw[:,:,2]>0).all()
    return raw


def sides(raw,rectangle):
    area,s,d = np.moveaxis(raw[...,2:],-1,0)
    if rectangle:
        return np.sqrt(area[...,None]*np.exp(np.stack((d,-d),axis=-1)))
    cos = np.divide(d,s,out=np.zeros_like(d),where=s!=0)
    assert np.max(abs(cos))<=1.+1.e-10
    offset = np.sinh(s)*cos
    return np.sqrt(4/np.pi*area[...,None]*(np.cosh(s)[...,None]+np.stack((offset,-offset),axis=-1)))


def effects(size,diff,position,mode):
    """Each edge can transfer apparent length but cannot change its total."""
    if mode=='direct':
        return np.zeros_like(diff),diff/size
    q = 2*(position[:,None]-position)/(size[:,None]+size)
    r2 = np.sum(q*q,axis=2)
    w = np.exp(-.5*r2)
    np.fill_diagonal(w,0.)
    own = np.empty_like(diff)
    for k in range(2):
        length = size[:,k]
        weight = w*np.sqrt(np.outer(length,length))
        if mode!='isotropic':
            axis = 1-k if mode=='perpendicular' else k
            weight *= np.divide(2*q[:,:,axis]**2,r2,out=np.ones_like(w),where=r2>0)
        own[:,k] = np.linalg.solve(np.diag(length+weight.sum(1))-weight,diff[:,k])
    return diff/size-own,own


def marks(*vectors):
    features = []
    for z in vectors:
        u,v = (10*z).clip(-3,3).T
        common = np.where(u*v>0,np.sign(u)*np.minimum(abs(u),abs(v)),0.)
        features.extend((u+v,abs(u-v),common))
    return np.column_stack(features)


def graphs(site,raw,field,hour):
    rect = sides(raw,True)
    if site=='Granada':
        np.testing.assert_allclose(abs(raw[...,4]),raw[...,3],atol=1.e-12)
        projected = rect
    else:
        projected = sides(raw,False)
    summary = {k:np.empty((len(raw),4,6)) for k in GRAPHS}
    for ix in images(field,hour):
        for t in range(4):
            center = .5*(raw[ix,t,:2]+raw[ix,t+1,:2])
            for mode in GRAPHS:
                if mode=='unprojected' and site=='Granada':
                    continue
                dims = rect if mode=='unprojected' else projected
                now,prior = dims[ix,t],dims[ix,t+1]
                summary[mode][ix,t] = marks(*effects((now+prior)*.5,now-prior,center,mode))
    if site=='Granada':
        summary['unprojected'] = summary['joint']
    return summary


def design(site,visible,features,mode):
    base = parent.design(*visible,'no_exchange')
    z = features[mode if mode in GRAPHS else 'joint']
    if mode=='separate':
        z = z[:,:,[0,1,3,4]]
    p = visible[1]
    terms = (p*(1-p))[:,None]*z.reshape(len(p),-1)
    columns = [base,terms,terms*((p-.1)/(p+.1))[:,None]]
    if mode!='shared':
        columns.append(terms*(-.5 if site=='Granada' else .5))
    return np.column_stack(columns)


def issue(pin):
    robust = freeze(pin)
    clock = parent.freeze(robust['lock'])
    spatial = parent.parent.freeze(clock['lock'])
    transfer = parent.parent.parent.freeze(spatial['lock'])
    panels,summary,shifts,files = {},{},{},{}
    for site in b.SITES:
        panels[site] = parent.inputs(site,(clock,spatial,transfer))
        visible,y,f,a,ids = panels[site]
        raw = measurements(site,visible[0],f,ids['key'])
        summary[site] = graphs(site,raw,f,visible[0][:,0])
        stamp = store_npz(HOME/(site+'_measurements.npz'),raw=raw,**summary[site])
        files[site] = dict(measurements=stamp,queries=len(a),pilot=len(y))
        shifts[site] = {}
        print('Geometry',site,stamp,flush=True)
    fits,gaps = {},{}
    for mode in FITS:
        loss = dict(average='average',nominal='joint').get(mode,'cool')
        stats,query = [],{}
        for site,(visible,y,f,_,_) in panels.items():
            n = len(y)
            matrix = design(site,visible,summary[site],mode)
            stats.append(parent.summarize(matrix[:n],y,f[:n],visible[0][:n,0],loss))
            query[site] = matrix[n:]
        beta,err = parent.fit(stats,loss)
        fits['coef_'+mode],gaps[mode] = beta,err
        for site in b.SITES:
            shifts[site][mode] = query[site]@beta
        del matrix,query
        print(mode,err,flush=True)
    for site,(_,_,_,a,ids) in panels.items():
        delta = shifts[site]
        rotated = np.empty_like(a)
        for ix in images(ids['field'],ids['hour']):
            rotated[ix] = np.roll(delta['joint'][ix],1)
        delta.update(rotate=rotated,half=.5*delta['joint'])
        pred = np.clip(a[:,None]+np.column_stack([delta[k] for k in MODES]),0.,1.)
        assert pred.shape==(b.SITES[site][0],len(NAMES)) and np.isfinite(pred).all()
        files[site]['file'] = store_npz(HOME/(site+'.npz'),pred=pred,names=NAMES,**ids,**fits)
    freeze(pin)
    for site,entry in files.items():
        b.checked(HOME/(site+'.npz'),entry['file'])
        b.checked(HOME/(site+'_measurements.npz'),entry['measurements'])
    note = dict(study=1021,sites=files,names=NAMES,lock=pin,prior=PRIOR,plan=PLAN,gradient=gaps)
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
