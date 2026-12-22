"""1042. Conditional division timing within the same linked cell."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit,logit
from scripts import division1040 as old
from scripts.systems_division_renewal import checked,digest,manifest

HOME = old.b.BASE/'2026-12-21-division-1042'
PLAN = '292e30cb7b594db9e68ae8f970f7ceaeca10235095ecaf983045e24f390671d6'
ISSUED = 'c126e8308f7e9f3a34a5a83dea216b375cba41d85f210769fddd40087c0c73f5'
FITS = ('reassigned','linear','older','zero','joint')
NAMES = ['crossover1042_'+k for k in ('reassigned','start','linear','older','zero',
                                      'plain','full','rotate')]+['crossover1042']


def freeze(key,pin):
    assert __debug__
    for rel,value in manifest(HOME/(key+'.sha256'),pin).items():
        checked(HOME/rel,value)
        checked(Path(rel).relative_to('repo'),value)
    checked(Path('docs/division1042_plan.md'),PLAN)


def pairs(y,link):
    j = np.flatnonzero((y==0)&(link>=0))
    j = j[y[link[j]]==1]
    return j,link[j]


def features(x):
    a,b = np.tanh(x/2).transpose(2,0,1)
    return np.dstack((a,b,a*a,a*b,b*b)).reshape(-1,20)


def design(raw,center,site,mode):
    x = raw-center
    if mode=='older':
        x[:,:5] = 0.
    if mode=='linear':
        x.reshape(-1,4,5)[:,:,2:] = 0.
    z = np.zeros((len(raw),80))
    z[:,:20] = x
    z[:,20*(site+1):20*(site+2)] = x*.5
    return z


def read(site,index,prior,anchor,issued,beta):
    ref = prior['sites'][site]
    archive = old.b.load(checked(old.PILOT/(site+'_measurements.npz'),ref['measurements']))
    packet = old.b.load(checked(old.HOME/(site+'.npz'),issued['sites'][site]['file']))
    x,p,y,start,ids,scale = old.read(site,prior,anchor)
    for k in ids:
        np.testing.assert_equal(packet[k],ids[k])
    n = len(y)
    j,i = pairs(archive['target'][:,0],archive['link'])
    np.testing.assert_equal(j,np.flatnonzero(archive['target'][:,1]==1))
    assert len(i)>0 and len(i)==len(np.unique(i))
    prior_change = np.concatenate([old.design(x[ix],p[ix],index,'joint')@beta
                                   for ix in old.batches(n)])
    offset = logit(p[:n])+.7*prior_change.clip(-1.5,1.5)
    base = logit(np.clip(start,1e-5,.99999))
    control = logit(packet['pred'][:,list(packet['names']).index('transition1040_full')])
    raw = features(x)
    w = expit(offset)*expit(-offset)
    center = w@raw[:n]/w.sum()
    return dict(raw=raw,center=center,n=n,j=j,i=i,index=index,offset=offset,
                base=base,query=.3*base+.7*control,ids=ids)


def fit(samples,mode):
    a = 16*np.eye(80)
    rhs = np.zeros(80)
    largest = max(s['n'] for s in samples.values())
    for s in samples.values():
        j,i = s['j'],s['i']
        if mode=='reassigned':
            j = np.roll(j,1)
        raw = s['raw']
        x = design(raw[i]-raw[j],0.,s['index'],mode)
        q = np.full(len(i),.5) if mode=='zero' else expit(s['offset'][i]-s['offset'][j])
        weight = np.sqrt(largest/s['n'])
        a += weight*x.T@((q*(1-q))[:,None]*x)
        rhs += weight*x.T@(1.-q)
    return np.linalg.solve(a,rhs)


def predict(s,fits):
    raw = s['raw'][s['n']:]
    start = expit(s['query'])
    predictions = []
    for mode,beta in fits.items():
        d = np.concatenate([design(raw[ix],s['center'],s['index'],mode)@beta
                            for ix in old.batches(len(raw))]).clip(-1.5,1.5)
        predictions.append(expit(s['query']+.35*d))
    joint = predictions.pop()
    predictions.insert(1,start)
    rotated = np.clip(start+old.rotate(joint-start,s['ids']),0,1)
    return np.column_stack([*predictions,expit(s['base']+.35*d),
                            expit(s['query']+d),rotated,joint])


def issue(pin):
    freeze('frozen',pin)
    prior = json.loads(checked(old.PILOT/'issued.json',old.PRIOR).read_bytes())
    anchor = json.loads(checked(old.PATHS/'issued.json',old.ANCHOR).read_bytes())
    earlier = json.loads(checked(old.HOME/'issued.json',ISSUED).read_bytes())
    beta = old.b.load(checked(old.HOME/'model.npz',earlier['model']))['joint']
    samples = {s:read(s,i,prior,anchor,earlier,beta) for i,s in enumerate(old.b.SITES)}
    fits = {k:fit(samples,k) for k in FITS}
    with (HOME/'model.npz').open('xb') as f:
        np.savez(f,**fits)
    sites = {}
    for site,s in samples.items():
        prob = predict(s,fits)
        assert np.isfinite(prob).all() and prob.shape==(len(s['base']),len(NAMES))
        file = HOME/(site+'.npz')
        with file.open('xb') as f:
            np.savez(f,**s['ids'],pred=prob,names=NAMES)
        sites[site] = dict(pilot=s['n'],queries=len(prob),pairs=len(s['i']),file=digest(file))
        print(site,sites[site],flush=True)
    freeze('frozen',pin)
    record = dict(study=1042,plan=PLAN,lock=pin,prior=ISSUED,model=digest(HOME/'model.npz'),
                  sites=sites,names=NAMES)
    print('Issued',old.save(HOME/'issued.json',record),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
