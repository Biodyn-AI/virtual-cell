"""1047. Estimate two latent shape processes using the closed historical pilot."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit,logit
from scripts import division1040 as old
from scripts import division1042 as last
from scripts.systems_division_renewal import checked,digest,manifest

HOME = old.b.BASE/'2026-12-21-division-1047'
TRACE = old.b.BASE/'2026-12-19-systems-division-growthclock'
PLAN = '82a2ecb93e9d66e3f8151aaa402d4842c5c061801c9747dff40b3f73c27324ff'
ISSUED = 'edda43ddc95b7fb089ada7bda272e67d865156bfa324358e64a011183e6084cc'
TRACES = 'ad1ab16a0415833dca2a6e4789000e69e06c5f862fecbb7dc1456701aa38feb6'
FITS = ('memoryless','shuffled','fast','slow','additive','endpoint','joint')
NAMES = ['switch1047_'+k for k in (*FITS[:-1],'full','rotate')]+['switch1047']


def freeze(key,pin):
    assert __debug__
    for rel,value in manifest(HOME/(key+'.sha256'),pin).items():
        checked(HOME/rel,value)
        checked(Path(rel).relative_to('repo'),value)
    checked(Path('docs/division1047_plan.md'),PLAN)


def normalize(a):
    return a/a.sum(-1,keepdims=True)


def initial():
    a,b = np.indices((3,3)).reshape(2,-1)-1
    r = a*a+b*b
    emission = np.exp(np.array([-1.5*r,.75*r,1.5*a,-1.5*a,1.5*b,-1.5*b]))
    return .06+.64*np.eye(6),normalize(emission)


def symbols(raw,count,n,step):
    x = raw[:,:8*step+1:step]
    change = x[:,:-1]-x[:,1:]
    valid = (np.arange(1,9)*step)<count[:,None]
    threshold = np.maximum(.02,np.median(abs(change[:n][valid[:n]]),axis=0))
    code = (change>threshold).astype(int)-(change< -threshold)+1
    tokens = 3*code[:,:,0]+code[:,:,1]
    tokens[~valid] = -1
    assert (tokens[:,0]>=0).all()
    return tokens[:,::-1],threshold


def expect(sequence,a,e):
    # All rows here have the same valid length, at most eight. Keeping the
    # likelihood unnormalized until the last step avoids per-step roundoff.
    likelihoods = e.T[sequence.T]
    alpha = [likelihoods[0]/6]
    for likelihood in likelihoods[1:]:
        alpha.append((alpha[-1]@a)*likelihood)
    beta = 1./alpha[-1].sum(1,keepdims=True)
    transitions,emissions = np.zeros_like(a),np.zeros_like(e)
    for t in reversed(range(sequence.shape[1])):
        for j,h in enumerate((alpha[t]*beta).T):
            emissions[j] += np.bincount(sequence[:,t],weights=h,minlength=9)
        if t:
            right = likelihoods[t]*beta
            transitions += a*(alpha[t-1].T@right)
            beta = right@a.T
    return transitions,emissions


def train(samples,level):
    base_a,base_e = initial()
    history = [(base_a,base_e)]
    groups = []
    for sample in samples.values():
        x = sample['codes'][level][:sample['n']]
        for length in range(1,9):
            use = (x>=0).sum(1)==length
            if use.any():
                groups.append((x[use,-length:],sample['weight']))
    for _ in range(6):
        ta,te = 128*base_a,128*base_e
        for seq,weight in groups:
            a,e = expect(seq,*history[-1])
            ta += weight*a
            te += weight*e
        history.append((normalize(ta),normalize(te)))
    return np.stack([np.column_stack(pair) for pair in history])


def forecast(x,a,e):
    q = np.full((len(x),6),1./6)
    for symbol in x[:,:-1].T:
        valid = symbol>=0
        q[valid] = normalize(q[valid]*e.T[symbol[valid]])@a
    return q


def read(site,index,prior,anchor,issued,traces,beta):
    path = TRACE/(site+'_measurements.npz')
    archive = old.b.load(checked(path,traces['sites'][site]['measurements']))
    packet = old.b.load(checked(last.HOME/(site+'.npz'),issued['sites'][site]['file']))
    x,p,y,_,ids,scale = old.read(site,prior,anchor)
    for k in ids:
        np.testing.assert_equal(packet[k],ids[k])
    n = len(y)
    change = np.clip(-np.diff(archive['raw'][:,:5],axis=1)/.15,-4,4).astype(np.float32)
    np.testing.assert_allclose(change,x*scale,rtol=0.,atol=2.e-15)
    codes,thresholds = zip(*(symbols(archive['raw'],archive['count'],n,k) for k in (1,4)))
    prior_change = np.concatenate([old.design(x[ix],p[ix],index,'joint')@beta
                                   for ix in old.batches(n)])
    offset = expit(logit(p[:n])+.7*prior_change.clip(-1.5,1.5))
    query = packet['pred'][:,list(packet['names']).index('crossover1042_start')]
    assert np.all((query>0)&(query<1))
    return dict(codes=codes,thresholds=np.array(thresholds).tolist(),n=n,y=y,
                p=offset,start=query,ids=ids)


def prepare(s,models):
    n = s['n']
    s['levels'] = []
    for codes,trace in zip(s['codes'],models,strict=True):
        a,e = trace[-1,:,:6],trace[-1,:,6:]
        q = forecast(codes,a,e)
        shuffled = np.vstack([np.roll(q[:n],1,axis=0),q[old.rotate(np.arange(n,len(q)),s['ids'])]])
        s['levels'].append((q,shuffled,e.T[codes[:,-1]]))


def features(levels,mode,ix):
    pieces = []
    endpoints = []
    for i,(q,shuffled,e) in enumerate(levels):
        if (mode=='slow' and i==0) or (mode=='fast' and i==1):
            continue
        prior = shuffled[ix] if mode=='shuffled' else q[ix]
        if mode=='memoryless':
            prior = np.full_like(prior,1./6)
        posterior = normalize(prior*e[ix])
        endpoints.append(posterior)
        pieces.append(posterior)
        if mode!='endpoint':
            pieces.append(posterior-prior)
    if len(endpoints)==2 and mode!='additive':
        pieces.append((endpoints[0][:,:,None]*endpoints[1][:,None,:]).reshape(-1,36))
    return np.column_stack(pieces)


def fit(samples,mode):
    size = {'fast':12,'slow':12,'additive':24,'endpoint':48}.get(mode,60)
    a = 16*np.eye(size)
    rhs = np.zeros(size)
    centers = []
    for s in samples.values():
        z = features(s['levels'],mode,slice(0,s['n']))
        w = s['p']*(1-s['p'])
        center = w@z/w.sum()
        centers.append(center)
        z -= center
        a += s['weight']*(z.T@(w[:,None]*z))
        rhs += s['weight']*(z.T@(s['y']-s['p']))
    return np.vstack([np.linalg.solve(a,rhs),*centers])


def predict(s,i,fits):
    start = s['start']
    base = logit(start)
    predictions = []
    for mode,coef in fits.items():
        z = features(s['levels'],mode,slice(s['n'],None))
        d = ((z-coef[i+1])@coef[0]).clip(-1.5,1.5)
        predictions.append(expit(base+.6*d))
    joint = predictions.pop()
    rotated = np.clip(start+old.rotate(joint-start,s['ids']),0,1)
    return np.column_stack([*predictions,expit(base+d),rotated,joint])


def issue(pin):
    freeze('frozen',pin)
    prior = json.loads(checked(old.PILOT/'issued.json',old.PRIOR).read_bytes())
    anchor = json.loads(checked(old.PATHS/'issued.json',old.ANCHOR).read_bytes())
    earlier = json.loads(checked(old.HOME/'issued.json',last.ISSUED).read_bytes())
    issued = json.loads(checked(last.HOME/'issued.json',ISSUED).read_bytes())
    traces = json.loads(checked(TRACE/'issued.json',TRACES).read_bytes())
    beta = old.b.load(checked(old.HOME/'model.npz',earlier['model']))['joint']
    samples = {s:read(s,i,prior,anchor,issued,traces,beta) for i,s in enumerate(old.b.SITES)}
    largest = max(s['n'] for s in samples.values())
    for s in samples.values():
        s['weight'] = np.sqrt(largest/s['n'])
    models = [train(samples,i) for i in range(2)]
    for s in samples.values():
        prepare(s,models)
    fits = {k:fit(samples,k) for k in FITS}
    with (HOME/'model.npz').open('xb') as f:
        np.savez(f,dynamics=np.stack(models),**fits)
    sites = {}
    for i,(site,s) in enumerate(samples.items()):
        prob = predict(s,i,fits)
        assert np.isfinite(prob).all() and prob.shape==(len(s['start']),len(NAMES))
        file = HOME/(site+'.npz')
        with file.open('xb') as f:
            np.savez(f,**s['ids'],pred=prob,names=NAMES)
        sites[site] = dict(pilot=s['n'],queries=len(prob),thresholds=s['thresholds'],file=digest(file))
        print(site,sites[site],flush=True)
    freeze('frozen',pin)
    record = dict(study=1047,plan=PLAN,lock=pin,prior=ISSUED,traces=TRACES,
                  model=digest(HOME/'model.npz'),sites=sites,names=NAMES)
    print('Issued',old.save(HOME/'issued.json',record),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
