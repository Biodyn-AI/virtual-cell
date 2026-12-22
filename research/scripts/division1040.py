"""Study 1040. Marginalize an uncertain ramp onset and a one-frame disturbance."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit, softmax
from scripts import systems_division_renewal as b
from scripts.repeat_live_observation import images

HOME = b.BASE/'2026-12-21-division-1040'
PLAN = '5712673eecef5bfe85c3d190365d1b5ebd9de43dbcffc2dc7ac382dc60864ab5'
PRIOR = 'cca5f1ecaf0ecb07a4e3712e906dc53e54c7c6e7a60247c1070cba55889db1a3'
ANCHOR = 'c9ac91454a1a4a36e58dfd1fe9e4badfb726fb6968e164c9da1b3f98974798d6'
PILOT = b.BASE/'2026-12-20-systems-division-horizons'
PATHS = b.BASE/'2026-12-19-systems-division-paths'
FITS = ('no_ramp','no_spike','white','shared','area','shape','joint')
NAMES = ['transition1040_'+k for k in (*FITS[:-1],'full','rotate')]+['transition1040']


def save(path, record):
    with path.open('x') as out:
        print(json.dumps(record,allow_nan=False),file=out)
    return b.digest(path)


def freeze(key, pin):
    assert __debug__
    for rel,value in b.manifest(HOME/(key+'.sha256'),pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    b.checked(Path('docs/division1040_plan.md'),PLAN)


def moments(x, mode):
    # The likelihood ratio to the null follows from a rank-one covariance update.
    keep = np.array([mode!='shape',mode!='area'])
    eye = np.eye(4)
    corr = .0 if mode=='white' else -.25
    precision = np.linalg.inv(eye+corr*(eye[1:].T@eye[:-1]+eye[:-1].T@eye[1:]))
    scores = [np.full(len(x),np.log(.55))]
    columns = []
    for family in range(2):
        if mode==('no_ramp','no_spike')[family]:
            continue
        if family==0:
            vectors = [eye[:k].sum(0)/np.sqrt(k) for k in (2,3,4)]
        else:
            vectors = [eye[0],*np.diff(eye,axis=0)]
        for v in vectors:
            r = precision@v
            denom = 1+4*v@r
            z = np.einsum('ntk,t->nk',x,r)*keep
            score = np.log((.20,.25)[family]/len(vectors))-.5*keep.sum()*np.log(denom)
            scores.append(score+2*np.sum(z*z,axis=1)/denom)
            a,c = np.clip(2*z/denom,-2,2).T
            columns.append((family,np.column_stack([np.ones(len(x)),a,c,a*a,a*c,c*c])))
    out = np.zeros((len(x),12))
    probs = softmax(np.stack(scores),axis=0)
    for (family,terms),weight in zip(columns,probs[1:],strict=True):
        out[:,6*family:6*(family+1)] += weight[:,None]*terms
    return out


def design(x,p,index,mode):
    terms = moments(x,mode)
    basis = np.column_stack((terms,terms*((p-.1)/(p+.1))[:,None]))
    if mode=='shared':
        return basis
    z = np.zeros((len(x),96))
    z[:,:24] = basis
    z[:,24*(index+1):24*(index+2)] = .5*basis
    return z


def scales(x):
    return np.clip(np.median(abs(x),axis=(0,1))/.67449,.125,1.5)


def rotate(delta,ids):
    permuted = delta.copy()
    for ix in images(ids['field'],ids['hour']):
        permuted[ix] = np.roll(delta[ix],1)
    return permuted


def read(site,prior,anchor):
    ref = prior['sites'][site]
    archive = b.load(b.checked(PILOT/(site+'_measurements.npz'),ref['measurements']))
    packet = b.load(b.checked(PILOT/(site+'.npz'),ref['file']))
    start = b.load(b.checked(PATHS/(site+'.npz'),anchor['sites'][site]['file']))
    ids = {k:packet[k] for k in ('field','hour','birth','key')}
    for k,value in ids.items():
        np.testing.assert_equal(start[k],value)
    y = (archive['target'][:,0]==1).astype(float)
    n = len(y)
    assert n==ref['pilot'] and ref['queries']==len(ids['field'])==b.SITES[site][0]
    assert set(ids['hour'])==set(range(48,72,2))
    x = archive['matrix']
    assert x.shape==(n+ref['queries'],45) and np.all(x[:,2:12:3]==1)
    steps = x[:,:12].reshape(-1,4,3)[:,:,:2].astype(float)
    scale = scales(steps[:n])
    paths = start['pred'][:,list(start['names']).index('paths_anchor')]
    return steps/scale,expit(4*x[:,-1].astype(float)),y,paths,ids,scale


def batches(n):
    for k in range(0,n,4096):
        yield slice(k,min(n,k+4096))


def fit(samples,mode):
    d = 24 if mode=='shared' else 96
    matrix = 32*np.eye(d)
    rhs = np.zeros(d)
    largest = max(len(row[2]) for row in samples.values())
    for i,(x,p,y,*_) in enumerate(samples.values()):
        weight = np.sqrt(largest/len(y))
        for ix in batches(len(y)):
            z = design(x[ix],p[ix],i,mode)
            matrix += weight*z.T@(z*(p[ix]*(1-p[ix]))[:,None])
            rhs += weight*z.T@(y[ix]-p[ix])
    return np.linalg.solve(matrix,rhs)


def predict(fits,x,p,index,anchor,ids):
    offset = logit(np.clip(anchor,1.e-5,.99999))
    prob = []
    for mode,beta in fits.items():
        change = np.concatenate([design(x[ix],p[ix],index,mode)@beta for ix in batches(len(p))])
        change = np.clip(change,-1.5,1.5)
        prob.append(expit(offset+.35*change))
    joint = prob.pop()
    other = np.clip(anchor+rotate(joint-anchor,ids),0,1)
    return np.column_stack([*prob,expit(offset+change),other,joint])


def issue(pin):
    freeze('frozen',pin)
    prior = json.loads(b.checked(PILOT/'issued.json',PRIOR).read_bytes())
    anchor = json.loads(b.checked(PATHS/'issued.json',ANCHOR).read_bytes())
    samples = {site:read(site,prior,anchor) for site in b.SITES}
    fits = {mode:fit(samples,mode) for mode in FITS}
    with (HOME/'model.npz').open('xb') as f:
        np.savez(f,**fits)
    sites = {}
    for i,(site,(x,p,y,start,ids,scale)) in enumerate(samples.items()):
        n = len(y)
        forecast = predict(fits,x[n:],p[n:],i,start,ids)
        assert np.isfinite(forecast).all() and forecast.shape==(len(start),len(NAMES))
        file = HOME/(site+'.npz')
        with file.open('xb') as f:
            np.savez(f,**ids,pred=forecast,names=NAMES)
        sites[site] = dict(pilot=n,queries=len(start),scale=scale.tolist(),file=b.digest(file))
        print(site,sites[site],flush=True)
    freeze('frozen',pin)
    record = dict(study=1040,plan=PLAN,lock=pin,prior=PRIOR,anchor=ANCHOR,
                  model=b.digest(HOME/'model.npz'),sites=sites,names=NAMES)
    print('Issued',save(HOME/'issued.json',record),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
