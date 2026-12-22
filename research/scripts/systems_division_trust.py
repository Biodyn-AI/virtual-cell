"""981. Estimate the value of recurrent evidence locally, using only earlier predictions."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_memory_score as parent
from scripts import systems_division_renewal as b
from scripts.repeat_live_observation import images
from scripts.systems_division_history import save


HOME = b.BASE/'2026-12-19-systems-division-trust'
PRIOR = '7661d669c655bc309b50897a5dfe121ab896386689aa7810626afc8541d06ceb'
PLAN = '72fc2aa85004c9996523940020fde7733fc469e739fdcd9c45b5901041a4f0ef'
MODES = ('constant','risk','loss','rotate','weak','strong','short','pooled','signed','phase','cell')
NAMES = tuple('trust_'+key for key in MODES)


def previous(rel):
    return b.checked(parent.HOME/rel,b.manifest(parent.HOME/'SHA256SUMS',PRIOR)[rel])


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_trust_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    return parent.freeze(b.digest(previous('frozen.sha256')))


def design(p,r,g,u,t,s,m):
    def contrast(x):
        return (r-x)/(r+x+.02)
    features = np.column_stack((p/(p+.05),r/(r+.05),g,u,t,contrast(p),contrast(s),contrast(m)))
    return np.rint(features*1000).astype(np.int32)


def products(x,p,r,y,f,d):
    """Accumulate the linear and quadratic terms of the local Brier objective by leaf."""
    n = len(y)
    _,idx,counts = np.unique(f,return_inverse=True,return_counts=True)
    wt = (n/len(counts))/counts[idx]
    delta = r[:n]-p[:n]
    terms = np.stack((wt*delta*(y-p[:n]),wt*delta**2))
    if d==0:
        return np.repeat(terms.sum(1,keepdims=True),len(p)-n,axis=1)
    pairs = np.random.default_rng(981).choice([-1,1],(48,2,8)).astype(np.int32)
    summed = np.zeros((2,len(p)-n))
    for signs in pairs:
        leaf = np.zeros(len(x),dtype=np.int32)
        for vector in signs:
            scores = x[:,:d]@vector[:d]
            splits = np.quantile(scores[:n],[.25,.5,.75])
            leaf = leaf*4+np.searchsorted(splits,scores,side='right')
        for j in range(2):
            summed[j] += np.bincount(leaf[:n],weights=terms[j],minlength=16)[leaf[n:]]
    return summed/len(pairs)


def weight(top,bottom,penalty,signed=False):
    return np.clip(top/(penalty+bottom),-.5 if signed else 0.,.5)


def predict(p,g,seq,y,f,h,a):
    n = len(y)
    b.require(h[:n].max()==46 and h[n:].min()==48 and len(p)==n+len(a),'Clock or alignment')
    r,s,m = seq[:,:,2:].sum(2)
    def terms(j,d):
        value = (r,s,m)[j]
        t = seq[j,:,2:4].sum(1)/value
        x = design(p,value,g,seq[j,:,1],t,s,m)
        return products(x,p,value,y,f[:n],d)
    coefficients = terms(0,8)
    z = weight(*coefficients,.25)
    rotated = z.copy()
    for ix in images(f[n:],h[n:]):
        rotated[ix] = z[np.roll(ix,1)]
    weights = dict(cell=z,rotate=rotated,signed=weight(*coefficients,.25,True),
                   weak=weight(*coefficients,.025),strong=weight(*coefficients,2.5))
    for key,d in [('constant',0),('risk',2),('loss',4)]:
        weights[key] = weight(*terms(0,d),.25)
    columns = {key:np.clip(a+v*(r[n:]-a),0.,1.) for key,v in weights.items()}
    for key,j,other in [('short',1,s),('pooled',2,m)]:
        columns[key] = a+weight(*terms(j,8),.25)*(other[n:]-a)
    columns['phase'] = p[n:]+z*(r[n:]-p[n:])
    return np.column_stack([columns[key] for key in MODES]),z


def issue(pin):
    receipt = freeze(pin)
    files = {}
    for site in b.SITES:
        name = site+'.npz'
        packet = b.load(b.checked(parent.network.HOME/name,receipt['files'][name]))
        phase,raw,f,h,y,anchor = parent.parent.inputs(site)
        np.testing.assert_equal(packet['field'],f)
        np.testing.assert_equal(packet['hour'],h)
        np.testing.assert_equal(packet['key'][len(y):],anchor['key'])
        np.testing.assert_equal(packet['average'],packet['prob'].mean(1,dtype=float))
        a = anchor['pred'][:,-1]
        scores,z = predict(phase,raw[:,1],packet['average'],y,f,h,a)
        b.require(np.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1,'Invalid probabilities')
        path = HOME/name
        with path.open('xb') as stream:
            np.savez(stream,pred=scores,base=a,weights=z,names=NAMES,
                     **{k:anchor[k] for k in ('key','hour','field','birth')})
        files[site] = dict(file=b.digest(path),pilot=len(y),events=int(y.sum()),queries=len(a),
                           mean=z.mean(),positive=float(np.mean(z>0)),percentiles=np.percentile(z,[10,50,90]).tolist())
        print(site,files[site],flush=True)
    freeze(pin)
    for site,entry in files.items():
        b.checked(HOME/(site+'.npz'),entry['file'])
        b.require(entry['queries']==b.SITES[site][0],'Missing forecast')
    release = dict(study=981,sites=files,names=NAMES,prior=PRIOR,network=parent.ISSUE,lock=pin)
    print('Issued',save(HOME/'issued.json',release),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
