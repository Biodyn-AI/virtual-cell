"""1049. Marginalize true motion trajectories in the presence of centroid error."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit,logit,softmax
from scripts import division1040 as old
from scripts import division1042 as last
from scripts.systems_division_renewal import checked,digest,manifest

HOME = old.b.BASE/'2026-12-21-division-1049'
HISTORY = old.b.BASE/'2026-12-17-division-trajectory-inputs'
PLAN = '1949a1c3695dde8953c79cda5e3aa9ff2ac32b98a956730bc6a45c9bd45d1069'
ISSUED = 'edda43ddc95b7fb089ada7bda272e67d865156bfa324358e64a011183e6084cc'
SEQUENCE = '0e6eb6b822eba9ea14fdd9ba3bf647f2846b5fa29b7dd767c87a69d4a277ba15'
FITS = ('exact','constant','raw','independent','regimes','additive','joint')
NAMES = ['motion1049_'+k for k in (*FITS[:-1],'full','rotate')]+['motion1049']


def freeze(key,pin):
    assert __debug__
    for rel,value in manifest(HOME/(key+'.sha256'),pin).items():
        checked(HOME/rel,value)
        checked(Path(rel).relative_to('repo'),value)
    checked(Path('docs/division1049_plan.md'),PLAN)


def steps(seq):
    # Archived displacements run from each previous center to the current
    # one. The negative difference is therefore the forward step.
    delta = np.diff(seq[:,::-1],axis=1)
    size = np.linalg.norm(delta[:,:,:2],axis=2)/.15
    size = np.pad(size.clip(0,3),((0,0),(1,1)),mode='edge')
    return -delta[:,:,2:],.1+.15*(size[:,:-1]+size[:,1:])


def drift(x,field,hour):
    out = np.zeros_like(x)
    for ix in old.images(field,hour):
        out[ix] = (x[ix].sum(0)-x[ix])/(len(ix)+3)
    return out


def covariances(independent):
    decay = np.array([0,0,.75,.65,.65])
    if independent:
        decay[:] = 0.
    sd = np.array([[.35]*4,[1.5]*4,[1.]*4,[1.25,1.25,.625,.375],[.375,.625,1.25,1.25]])
    lag = abs(np.subtract.outer(np.arange(4),np.arange(4)))
    return decay[:,None,None]**lag*sd[:,:,None]*sd[:,None,:]


def features(v,error,mode):
    d = np.diff(np.eye(5),axis=0)
    if mode=='exact':
        error = np.zeros_like(error)
    if mode=='constant':
        error = np.full_like(error,.4)
    noise = ((error**2)[:,None,:]*d)@d.T
    logs,terms = [],[]
    for motion in covariances(mode=='independent'):
        c = motion+noise
        step = np.linalg.solve(c,v)
        logs.append(-np.linalg.slogdet(c)[1]-.5*np.sum(step*v,axis=(1,2)))
        mean = motion@step
        energy = np.sum(mean**2,axis=2)
        dot = np.sum(mean[:,-1]*mean[:,-2],axis=1)
        cosine = dot/np.sqrt((1+energy[:,-1])*(1+energy[:,-2]))
        residual = np.sum((v[:,-1]-mean[:,-1])**2,axis=1)
        terms.append(np.column_stack([np.ones(len(v)),np.log1p(energy[:,-1]),
                                      np.log1p(energy.mean(1)),np.log1p(residual),cosine]))
    return (softmax(np.array(logs).T,1)[:,:,None]*np.stack(terms,axis=1)).reshape(-1,25)


def observations(site,ids,y):
    tag = 'history_'+site
    files = json.loads(old.b.previous('inputs.json').read_text())['panels'][tag]['inputs']
    def fetch(k):
        file = '2026-12-14-division-live-history/'+site+'/'+k+'.npz'
        return old.b.load(checked(old.b.BASE/file,files[file]))
    pilot,query = fetch('pilot'),fetch('query')
    h = pilot['x'][:,0]
    assert max(h)==46 and set(query)=={'x','key','field'}
    ix = np.flatnonzero((h>=24)&(h%2==0))
    np.testing.assert_equal(pilot['lag'][ix]>0,y.astype(bool))
    x,f,keys = (np.concatenate([pilot[k][ix],query[k]]) for k in ('x','field','key'))
    rows = np.r_[ix,np.arange(len(h),len(h)+len(query['key']))]
    for k in ('key','field'):
        np.testing.assert_equal(ids[k],query[k])
    np.testing.assert_equal(ids['hour'],query['x'][:,0])
    item = tag+'.npz'
    pin = manifest(HISTORY/'SHA256SUMS',SEQUENCE)[item]
    with np.load(checked(HISTORY/item,pin)) as history:
        assert int(history['train_n'])==len(h) and history['mask'][rows,:5].all()
        for k,r in [('hour',x[:,0]),('key',keys),('field',f)]:
            np.testing.assert_equal(history[k][rows],r)
        seq = history['seq'][rows,:5].astype(float)
    np.testing.assert_allclose(seq[:,0,:2],x[:,15:17],atol=2.e-6,rtol=2.e-6)
    np.testing.assert_equal(seq[:,0,2:],0.)
    velocity,error = steps(seq)
    speed = np.linalg.norm(velocity,axis=2)
    original = np.c_[speed[:,-1],speed[:,:-1].mean(1),np.linalg.norm(velocity.sum(1),axis=1)]
    np.testing.assert_allclose(original,x[:,23:26],atol=2.e-6,rtol=2.e-6)
    local = velocity-drift(velocity,f,x[:,0])
    scale = max(.01,np.median(np.linalg.norm(local[:len(y)],axis=2))/np.sqrt(2*np.log(2)))
    def normalize(z):
        return z/np.maximum(scale,np.linalg.norm(z,axis=2,keepdims=True)/6)
    return normalize(velocity),normalize(local),error,scale,pin


def read(site,index,prior,anchor,issued,beta):
    x,p,y,_,ids,_ = old.read(site,prior,anchor)
    packet = old.b.load(checked(last.HOME/(site+'.npz'),issued['sites'][site]['file']))
    for k in ids:
        np.testing.assert_equal(packet[k],ids[k])
    n = len(y)
    change = np.concatenate([old.design(x[ix],p[ix],index,'joint')@beta for ix in old.batches(n)])
    offset = expit(logit(p[:n])+.7*change.clip(-1.5,1.5))
    query = packet['pred'][:,list(packet['names']).index('crossover1042_start')]
    raw,v,error,scale,pin = observations(site,ids,y)
    return dict(raw=raw,v=v,error=error,n=n,y=y,p=p,r=offset,start=query,
                ids=ids,scale=scale,source=pin)


def design(s,mode):
    v = s['raw'] if mode=='raw' else s['v']
    if mode in ('regimes','additive','joint'):
        # These three regressions use identical posterior moments.
        if 'moments' not in s:
            s['moments'] = np.vstack([features(v[ix],s['error'][ix],'joint')
                                      for ix in old.batches(len(v))])
        raw = s['moments']
    else:
        raw = np.vstack([features(v[ix],s['error'][ix],mode) for ix in old.batches(len(v))])
    if mode=='additive':
        return raw.copy()
    if mode=='regimes':
        raw = raw[:,::5]
    return np.column_stack((raw,raw*((s['p']-.1)/(s['p']+.1))[:,None]))


def fit(samples,mode):
    size = {'regimes':10,'additive':25}.get(mode,50)
    a = 16*np.eye(size)
    rhs = np.zeros(size)
    centers,queries = [],[]
    for s in samples.values():
        z = design(s,mode)
        n,r = s['n'],s['r']
        w = r*(1-r)
        center = w@z[:n]/w.sum()
        centers.append(center)
        z -= center
        a += s['weight']*(z[:n].T@(w[:,None]*z[:n]))
        rhs += s['weight']*(z[:n].T@(s['y']-r))
        queries.append(z[n:].copy())
    beta = np.linalg.solve(a,rhs)
    for s,q in zip(samples.values(),queries,strict=True):
        change = (q@beta).clip(-1.5,1.5)
        s['pred'].append(expit(logit(s['start'])+.35*change))
        if mode=='joint':
            joint = s['pred'].pop()
            rotated = np.clip(s['start']+old.rotate(joint-s['start'],s['ids']),0,1)
            s['pred'].extend((expit(logit(s['start'])+change),rotated,joint))
    return np.vstack([beta,*centers])


def issue(pin):
    freeze('frozen',pin)
    prior = json.loads(checked(old.PILOT/'issued.json',old.PRIOR).read_bytes())
    anchor = json.loads(checked(old.PATHS/'issued.json',old.ANCHOR).read_bytes())
    earlier = json.loads(checked(old.HOME/'issued.json',last.ISSUED).read_bytes())
    issued = json.loads(checked(last.HOME/'issued.json',ISSUED).read_bytes())
    beta = old.b.load(checked(old.HOME/'model.npz',earlier['model']))['joint']
    samples = {s:read(s,i,prior,anchor,issued,beta) for i,s in enumerate(old.b.SITES)}
    largest = max(s['n'] for s in samples.values())
    for s in samples.values():
        s['weight'] = np.sqrt(largest/s['n'])
        s['pred'] = []
    fits = {k:fit(samples,k) for k in FITS}
    with (HOME/'model.npz').open('xb') as f:
        np.savez(f,**fits)
    sites = {}
    for site,s in samples.items():
        prob = np.column_stack(s['pred'])
        assert np.isfinite(prob).all() and prob.shape==(len(s['start']),len(NAMES))
        file = HOME/(site+'.npz')
        with file.open('xb') as f:
            np.savez(f,**s['ids'],pred=prob,names=NAMES)
        sites[site] = dict(pilot=s['n'],queries=len(prob),scale=s['scale'],source=s['source'],file=digest(file))
        print(site,sites[site],flush=True)
    freeze('frozen',pin)
    record = dict(study=1049,plan=PLAN,lock=pin,prior=ISSUED,history=SEQUENCE,
                  model=digest(HOME/'model.npz'),sites=sites,names=NAMES)
    print('Issued',old.save(HOME/'issued.json',record),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
