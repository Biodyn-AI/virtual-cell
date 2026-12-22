"""One-way transfer to cell-line ion intensities without receiving citrate shares."""
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor
from scripts.citrate1080 import precursor, constrained
from scripts import citrate1056 as base

STUDIES={
    'ST000114':('Kentucky','AN000194','13C-Glc',8),
    'ST001045':('Kentucky','AN001709','13CGlc',6),
    'ST003123':('Wistar','AN005117','U-13C6',18),
    'ST003148':('Wistar','AN005165','[13C6] D-glucose',9)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def roster(root,study):
    _,_,token,expected=STUDIES[study]
    rows=json.loads((root/'catalog'/f'{study}_factors.json').read_bytes()).values()
    chosen=[r for r in rows if token in (r['local_sample_id'] if study=='ST000114' else r['factors'])]
    if len(chosen)!=expected or len({r['local_sample_id'] for r in chosen})!=expected:
        raise ValueError(f'Unexpected metadata for {study}')
    return chosen


def channel(name):
    match=re.fullmatch(r'(lactate|malate|citrate)(?:-13C0?(\d)| C13-label-(\d)| C12 PARENT)',name,re.I)
    if not match:
        return None
    start,last={'lactate':(0,3),'malate':(4,4),'citrate':(9,6)}[match[1].lower()]
    k=int(match[2] or match[3] or 0)
    return start+k if k<=last else None


def profiles(values):
    valid=(np.isfinite(values)&(values>=0)).all(1)
    for start,end in [(0,4),(4,9),(9,16)]:
        valid&=values[:,start+1:end].sum(1)>0
    blocks=np.split(values[valid],[4,9],axis=1)
    a,b,y=[block/block.sum(1,keepdims=True) for block in blocks]
    return valid,np.column_stack([a,b,y[:,1:].sum(1)]),y[:,1:]


def historical(root):
    xs,ys,weights=[],[],[]
    for site,share in [('Michigan',.5),('Texas',.25),('Kidney',.25)]:
        packet,y,_=base.load(root,site)
        blocks=[]
        for b in np.split(packet['t'],[4,9],axis=1)[:2]:
            v=.02*(b[:,:-1]/b[:,[-1]])**2
            blocks.append(np.c_[1-v.sum(1),v])
        xs.append(np.column_stack([*blocks,packet['m']]))
        ys.append(y)
        people,ix,counts=np.unique(packet['d'],return_inverse=True,return_counts=True)
        weights.append(share/(len(people)*counts[ix]))
    return tuple(np.concatenate(x) for x in (xs,ys,weights))


def features(x):
    first,second,m=precursor(x[:,:4]),x[:,4:9],x[:,-1]
    conditional=constrained(first,second,m)[0]/m[:,None]
    plain=np.stack([np.convolve(a,b)[1:] for a,b in zip(first,second)])
    plain/=plain.sum(1,keepdims=True)
    return np.sqrt(np.column_stack([x,1-m]).clip(0)/3),conditional,plain


def train(x,y,weights):
    f,c,_=features(x)
    w=weights*x[:,-1]
    w/=w.sum()
    truth=y/x[:,[-1]]
    np.testing.assert_allclose(truth.sum(1),1.,atol=1.e-9)
    center=w@truth
    targets=np.hstack([truth-c,truth-center,truth-np.roll(c,1,1)])
    gram=cdist(f,f,'sqeuclidean')
    kernel={h:np.linalg.solve(np.exp(-gram/h)+np.diag(.02/w),targets) for h in (.04,.4)}
    linear=np.linalg.solve(f.T@(w[:,None]*f)+.001*np.eye(f.shape[1]),f.T@(w[:,None]*(truth-center)))
    trees=ExtraTreesRegressor(n_estimators=256,min_samples_leaf=2,random_state=1084,n_jobs=1)
    trees.fit(f,truth,sample_weight=w)
    return f,kernel,linear,trees,truth,center


def apply(fit,query):
    f,kernel,linear,trees,truth,center=fit
    q,c,plain=features(query)
    distances=cdist(q,f,'sqeuclidean')
    updates=np.mean([np.exp(-distances/h)@coeff for h,coeff in kernel.items()],axis=0)
    residual,learned,rotated=np.split(updates,3,axis=1)
    forecasts=dict(uniform=np.full_like(c,1/6),mean=np.broadcast_to(center,c.shape),
                   plain=plain,constrained=c,linear=center+q@linear,trees=trees.predict(q),
                   nearest=truth[np.argsort(distances,axis=1)[:,:5]].mean(1),
                   no_chem=center+learned,rotated=np.roll(c,1,axis=1)+rotated,
                   hybrid1084=c+residual)
    return {k:base.previous.base.project(v)*query[:,[-1]] for k,v in forecasts.items()}


def bank(x,y,w,query):
    return apply(train(x,y,w),query)


def aggregate(loss,conditions):
    return np.mean([loss[conditions==c].mean(0) for c in np.unique(conditions)],axis=0)


def comparisons(predictions,y):
    rivals=[k for k in predictions if k!='hybrid1084']
    bank=dict(predictions)
    for left,right in itertools.combinations(rivals,2):
        for weight in (.25,.5,.75):
            bank[f'{left}-{weight:g}-{right}']=weight*bank[left]+(1-weight)*bank[right]
    loss=np.stack([abs(p-y).sum(1)/2 for p in bank.values()],axis=1)
    return list(bank),loss


def freeze(root):
    folder=root/'tracer'
    folder.mkdir(exist_ok=True)
    x,y,w=historical(root)
    fit=train(x,y,w)
    # Detect changes to training inputs and the actual fitted coefficients and tree rules.
    f,kernel,linear,trees,truth,center=fit
    sha=hashlib.sha256()
    for a in [f,*kernel.values(),linear,truth,center]:
        sha.update(a.tobytes())
    for tree in trees.estimators_:
        for name in ['children_left','children_right','feature','threshold','value']:
            sha.update(getattr(tree.tree_,name).tobytes())
    receipt=dict(model=sha.hexdigest(),training_rows=len(x),code=digest(Path(__file__)),
                 protocol=digest(Path('docs/transfer1084_plan.md')),
                 roster={s:len(roster(root,s)) for s in STUDIES},
                 metadata={s:digest(root/'catalog'/f'{s}_factors.json') for s in STUDIES})
    file=folder/'freeze.json'
    if file.exists():
        if receipt!=json.loads(file.read_text()):
            raise ValueError('Frozen model mismatch')
    else:
        with file.open('x') as out:
            json.dump(receipt,out,indent=2)
    return fit


if __name__=='__main__':
    freeze(Path(sys.argv[1]))
