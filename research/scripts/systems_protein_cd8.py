"""Reference-only conditional CD4 ranking given six observed markers."""
import sys
import time

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from scripts import systems_protein_adaptive as adapt
from scripts import systems_protein_cd8_inputs as inputs
from scripts.repeat_percentile_projection import project

K=(12,64)
BASE=['pooled_ridge','local_ridge','knn12','weighted12','knn64','weighted64',
      'extra2','extra8','forest2','forest8','boost3','boost6',
      'rank_cdf','count_cdf','kernel_local','kernel_pooled']
ADD=['cd8_conditional','simplex','equal','adaptive875','without_cdf','mean_loss']
NAMES=BASE+ADD+['diagnostic883']
# Five conditional directions per coordinate, six distribution summaries,
# seven other measured or predicted coordinates, twelve adaptive directions.
WIDTH=77
ANCHOR=[6,10,12,15]


def split(x,y,j):
    if not 0<=j<4 or x.shape!=(len(y),128,6) or y.shape!=(len(x),128):
        raise ValueError('Wrong reference block')
    test=np.arange(128)//32==j
    return x[:,~test],y[:,~test],list(x[:,test]),list(y[:,test])


def neighbors(x,y,q):
    """Fractional votes for tied boundary distances. Never use row order to split ties."""
    rows=[]
    for start in range(0,len(q),192):
        dist=cdist(q[start:start+192],x)
        cuts=np.partition(dist,np.array(K)-1,axis=1)
        cols=[]
        for k in K:
            cutoff=cuts[:,k-1:k]
            lower=dist<cutoff
            tied=dist==cutoff
            votes=lower+tied*((k-lower.sum(1))/tied.sum(1))[:,None]
            cols.append(votes@y/k)
            scaled=votes/np.maximum(dist,.1)
            cols.append((scaled@y)/scaled.sum(1))
        rows.append(np.column_stack(cols))
    return np.vstack(rows)


def distribution(cdf):
    """Integrate ordered conditional masses over this person's estimated rank population."""
    mass=np.diff(np.column_stack([np.zeros(len(cdf)),cdf,np.ones(len(cdf))]),axis=1)
    if mass.min()<-1.e-10:
        raise ValueError('Invalid cumulative estimate')
    mass=mass.clip(min=0.)
    pooled=mass.mean(0)
    position=np.cumsum(pooled)-.5*pooled
    pred=mass@position
    spread=np.maximum(mass@(position**2)-pred**2,0.)
    return np.column_stack([pred,spread,(mass**2).sum(1)])


def conditional(x,raw,rank,q,ends,seed):
    # Fit one set of leaves to both cumulative distributions. Averaging the
    # responses in leaves preserves monotonicity at every threshold.
    levels=np.arange(1,16)/16
    cuts=np.quantile(raw,levels,method='inverted_cdf')
    train=np.column_stack([rank[:,None]<=levels,raw[:,None]<=cuts])
    reg=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=4,max_features=.8,n_jobs=1,
                            random_state=seed)
    pred=reg.fit(x,train).predict(q)
    return [np.column_stack([distribution(p[:,:15]),distribution(p[:,15:])])
            for p in np.split(pred,ends[:-1])]


def kernel(x,y,q):
    out=[]
    for start in range(0,len(q),192):
        dist=cdist(q[start:start+192],x,'sqeuclidean')
        w=np.exp(-.5*dist/1.2**2)
        out.append((w@y)/(w.sum(1)+.2))
    return np.concatenate(out)


def empirical(p):
    return project(p-p.mean(0)+.5)-.5


def residuals(a,context,target):
    # Adapt study 875 to one output. Only the current fitting references
    # contribute to the residual. Each context starts with these known rows.
    n=len(target)
    mapped=[]
    crosses=[]
    for h in (.45,1.2):
        m=adapt.backward(context[n:],context[:n],a[:,None],h)[:,0]
        error=target-m
        error-=error.mean()
        mapped.append(error)
        crosses.append(12*m@error/n)
    return np.stack(mapped),np.array(crosses)


def design(j,parts,dist,coords,n):
    p=parts[j]
    a=p[:,ANCHOR].mean(1)
    c=coords[j][n:]
    # The first seven coordinates do not require a fitted distribution.
    observed=[c[:,6],c[:,11],c[:,6]*c[:,11],c[:,0],c[:,5],c[:,0]*c[:,5],4*a]
    post=dist[j]
    contexts=np.column_stack([*observed,4*(post[:,0]-.5),12*post[:,1],post[:,2],
                              4*(post[:,3]-.5),12*post[:,4],post[:,5]])
    contexts=np.clip(contexts,-3.,3.)
    directions=np.column_stack([a,p[:,6:10].mean(1)-a,p[:,10:12].mean(1)-a,
                                p[:,12:14].mean(1)-a,p[:,2:6].mean(1)-a])
    return (contexts[:,:,None]*directions[:,None,:]).reshape(len(p),65)


def adaptive_design(j,parts,coords,n,errors):
    p=parts[j]
    a=p[:,ANCHOR].mean(1)
    depth=coords[j][n:,:6].mean(1)
    cols=[]
    for block,offset in (([j],2.),([i for i in range(len(parts)) if i!=j],32.)):
        source=np.vstack([coords[i][:n,:6] for i in block])
        d=cdist(coords[j][n:,:6],source,'sqeuclidean')
        for k,h in enumerate((.45,1.2)):
            r=np.concatenate([errors[i][0][k] for i in block])
            effect=adapt.forward(adapt.kernel(d,h),r[:,None],offset)[0][:,0]
            slope=a*np.mean([errors[i][1][k] for i in block])
            cols.extend([effect,slope,effect*depth])
    return np.column_stack(cols)


def base(x,y,q,seed):
    n=x.shape[1]
    ends=np.cumsum(list(map(len,q)))
    coords=[inputs.features(u,v) for u,v in zip(x,q,strict=True)]
    train=np.vstack([c[:n] for c in coords])
    query=np.vstack([c[n:] for c in coords])
    target=np.stack([(inputs.ranks(v)-.5)*n/(n-1) for v in y])
    pooled=target.ravel()
    local=[Ridge(alpha=12.).fit(c[:n],t).predict(c[n:]) for c,t in zip(coords,target,strict=True)]
    forecasts=[Ridge(alpha=24.).fit(train,pooled).predict(query),np.concatenate(local)]
    forecasts.extend(neighbors(train,pooled,query).T)
    for family in (ExtraTreesRegressor,RandomForestRegressor):
        for size in (2,8):
            reg=family(n_estimators=128,min_samples_leaf=size,max_features=.85,
                       n_jobs=1,random_state=seed)
            forecasts.append(reg.fit(train,pooled).predict(query))
            del reg
    for depth in (3,6):
        reg=HistGradientBoostingRegressor(max_iter=130,learning_rate=.06,l2_regularization=1.,
              max_depth=depth,early_stopping=False,random_state=seed)
        forecasts.append(reg.fit(train,pooled).predict(query))
    dist=conditional(train,y.ravel(),pooled+.5,query,ends,seed)
    forecasts.extend((np.vstack(dist)[:,[0,3]]-.5).T)
    forecasts.append(np.concatenate([kernel(c[:n,:6],t,c[n:,:6]) for c,t in zip(coords,target,strict=True)]))
    forecasts.append(kernel(train[:,:6],pooled,query[:,:6]))
    parts=[empirical(p) for p in np.split(np.column_stack(forecasts),ends[:-1])]
    errors=[residuals(p[:,ANCHOR].mean(1),c,t) for p,c,t in zip(parts,coords,target,strict=True)]
    rows=[]
    for j,p in enumerate(parts):
        h=np.column_stack([design(j,parts,dist,coords,n),adaptive_design(j,parts,coords,n,errors)])
        rows.append((p+.5,h-h.mean(0)))
    return rows


def moments(rows,test):
    grams=[]
    for (p,z),y in zip(rows,test,strict=True):
        residual=np.column_stack([p-inputs.ranks(y)[:,None],z])
        grams.append(residual.T@residual/len(y))
    return np.mean(grams,axis=0)


def solver(stats):
    n=len(BASE)
    denom=np.diagonal(stats[:,:n,:n],axis1=1,axis2=2).min(1).clip(min=1.e-6)
    g=stats/denom[:,None,None]
    weights=np.zeros((len(ADD),n+WIDTH))
    checks={}
    for i,cols in enumerate((range(65),[],None,range(65,77),range(35),range(65))):
        if cols is None:
            weights[i,:n]=1/n
            continue
        keep=np.r_[np.arange(n),n+np.asarray(cols,int)]
        w,checks[ADD[i]]=adapt.profile(g[:,keep,:][:,:,keep],n,i!=5)
        weights[i,keep]=w
    return weights,checks


def assemble(records,coeff,baseline):
    out=[]
    start=0
    for p,z in records:
        raw=np.column_stack([p,z])@coeff.T
        out.append(np.column_stack([p,project(raw),baseline[start:start+len(p)]]))
        start+=len(p)
    if start!=len(baseline):
        raise ValueError('Incorrect baseline length')
    return np.vstack(out)


def issue(site,lock):
    inputs.authenticate('models.json',lock)
    out=inputs.ROOT/'models'
    out.mkdir(exist_ok=True)
    inputs.guard(760_000_000)
    x,y,q,ids,ends,baseline,reference_ids=inputs.cohort(site)
    stats=[]
    held=[]
    for j in range(4):
        u,v,w,t=split(x,y,j)
        records=base(u,v,w,889+j)
        stats.append(moments(records,t))
        held.append(np.concatenate([np.column_stack(r) for r in records]))
        print('Calibrated',site,j,inputs.guard(760_000_000),flush=True)
    coeff,proof=solver(np.stack(stats))
    records=base(x,y,q,893)
    pred=assemble(records,coeff,baseline)
    inputs.check(pred.shape==(len(ids),len(NAMES)) and np.isfinite(pred).all()
                 and pred.min()>=0 and pred.max()<=1,'Invalid forecast')
    path=out/(site+'.npz')
    with path.open('xb') as f:
        np.savez(f,ids=ids,ends=ends,pred=pred,z=np.vstack([r[1] for r in records]),
                 coeff=coeff,folds=np.stack(held),products=np.stack(stats),reference_ids=reference_ids)
    return inputs.write(out/(site+'.json'),dict(site=site,lock=lock,methods=NAMES,
                        checks=proof,file=inputs.sha(path),peak=inputs.guard(760_000_000),
                        completed=time.time()))


if __name__=='__main__':
    print('Saved',sys.argv[1],issue(*sys.argv[1:]),flush=True)
