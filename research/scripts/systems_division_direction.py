"""1036. Split risk from trajectory features that change sign under time reversal."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
from scripts import systems_division_horizons as parent
from scripts import systems_division_paths as paths
from scripts import systems_division_renewal as b
from scripts.systems_division_memory import store_npz
from scripts.systems_division_history import save
from scripts.repeat_live_observation import images

HOME = b.BASE/'2026-12-21-systems-division-direction'
PLAN = '2852c5ae72b912aef2080fbe84b7161fb74d15a76999e000f2088e956169b6e0'
PRIOR = 'cca5f1ecaf0ecb07a4e3712e906dc53e54c7c6e7a60247c1070cba55889db1a3'
ANCHOR = 'c9ac91454a1a4a36e58dfd1fe9e4badfb726fb6968e164c9da1b3f98974798d6'
FITS = ('even','odd','net','area','shape','plain','joint')
MODES = (*FITS[:-1],'reverse','full','quarter','rotate','joint')
NAMES = tuple('direction_'+mode for mode in MODES)
W = np.random.default_rng(1036).standard_normal((8,48))/np.sqrt(8)*np.tile([.5,1,2],16)


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_direction_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = json.loads(b.checked(parent.HOME/'issued.json',PRIOR).read_text())
    assert old['study']==1035 and old['prior']==parent.PRIOR
    return old


def reverse(seq):
    return -seq[:,::-1]


def map_steps(seq):
    phase = seq.reshape(len(seq),8)@W
    return np.column_stack((np.cos(phase)-1,np.sin(phase)))/np.sqrt(48)


def features(seq,p,mode):
    if mode=='net':
        seq = np.repeat(seq.mean(1,keepdims=True),4,axis=1)
    if mode in ('area','shape'):
        seq = seq*np.array([mode=='area',mode=='shape'])
    front,back = map_steps(seq),map_steps(reverse(seq))
    odd,even = (front-back)*.5,(front+back)*.5
    x = {'even':even,'odd':odd}.get(mode)
    if x is None:
        x = np.column_stack((odd,even))
    if mode=='plain':
        return x
    return np.column_stack((x,x*((p-.1)/(p+.1))[:,None]))


def accumulate(stats,x,p,y,weight):
    if stats is None:
        stats = (8*np.eye(x.shape[1]),np.zeros(x.shape[1]))
    lhs,rhs = stats
    lhs += weight*(x.T@(x*(p*(1-p))[:,None]))
    rhs += weight*(x.T@(y-p))
    return lhs,rhs


def solve(stats):
    lhs,rhs = stats
    beta = np.linalg.solve(lhs,rhs)
    np.testing.assert_allclose(lhs@beta,rhs,rtol=1.e-10,atol=1.e-10)
    return beta


def forecasts(anchor,ids,changes):
    offset = logit(anchor.clip(1.e-5,.99999))
    pred = {key:expit(offset+.5*v.clip(-1.5,1.5)) for key,v in changes.items()}
    for key,scale in [('full',1.),('quarter',.25)]:
        pred[key] = expit(offset+scale*changes['joint'].clip(-1.5,1.5))
    delta = pred['joint']-anchor
    rotate = delta.copy()
    for ix in images(ids['field'],ids['hour']):
        rotate[ix] = np.roll(delta[ix],1)
    pred['rotate'] = (anchor+rotate).clip(0,1)
    return np.column_stack([pred[k] for k in MODES])


def read(site,old,reference):
    receipt = old['sites'][site]
    archive = b.load(b.checked(parent.HOME/(site+'_measurements.npz'),receipt['measurements']))
    packet = b.load(b.checked(parent.HOME/(site+'.npz'),receipt['file']))
    start = b.load(b.checked(paths.HOME/(site+'.npz'),reference['sites'][site]['file']))
    ids = {k:packet[k] for k in ('field','hour','birth','key')}
    for k,value in ids.items():
        np.testing.assert_equal(start[k],value)
    matrix = archive['matrix']
    n,q = receipt['pilot'],receipt['queries']
    assert matrix.shape==(n+q,45) and len(ids['hour'])==q
    assert ids['hour'].min()==48 and ids['hour'].max()==70 and len(archive['target'])==n
    steps = matrix[:,:12].reshape(-1,4,3)
    assert np.all(steps[:,:,2]==1) and np.isfinite(matrix).all()
    anchor = start['pred'][:,list(start['names']).index('paths_anchor')]
    return (steps[:,:,:2].astype(float),expit(4*matrix[:,-1].astype(float)),
            (archive['target'][:,0]==1).astype(float),anchor,ids)


def batches(n):
    # Pilot and query features share storage, so the final slice must stop at n.
    for i in range(0,n,4096):
        yield slice(i,min(n,i+4096))


def issue(pin):
    old = freeze(pin)
    reference = json.loads(b.checked(paths.HOME/'issued.json',ANCHOR).read_text())
    samples = {site:read(site,old,reference) for site in b.SITES}
    largest = max(len(y) for _,_,y,_,_ in samples.values())
    coefs = {}
    for mode in FITS:
        stats = None
        for seq,p,y,_,_ in samples.values():
            for ix in batches(len(y)):
                x = features(seq[ix],p[ix],mode)
                stats = accumulate(stats,x,p[ix],y[ix],np.sqrt(largest/len(y)))
        coefs[mode] = solve(stats)
        print('Fit',mode,flush=True)
    model = store_npz(HOME/'model.npz',directions=W,**coefs)
    files = {}
    for site,(seq,p,y,anchor,ids) in samples.items():
        n = len(y)
        seq,p = seq[n:],p[n:]
        shifts = {}
        for mode in (*FITS,'reverse'):
            key = 'joint' if mode=='reverse' else mode
            source = reverse(seq) if mode=='reverse' else seq
            shifts[mode] = np.concatenate([features(source[ix],p[ix],key)@coefs[key] for ix in batches(len(p))])
        pred = forecasts(anchor,ids,shifts)
        assert np.isfinite(pred).all() and pred.shape==(len(p),len(NAMES))
        digest = store_npz(HOME/(site+'.npz'),pred=pred,names=NAMES,**ids)
        files[site] = dict(file=digest,queries=len(p),pilot=n)
    freeze(pin)
    record = dict(study=1036,sites=files,names=NAMES,lock=pin,prior=PRIOR,
                  anchor=ANCHOR,plan=PLAN,model=model)
    print('Issued',save(HOME/'issued.json',record),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
