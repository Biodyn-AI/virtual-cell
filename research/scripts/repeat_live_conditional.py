"""Learn relative risk within an image, keeping its issued risk values fixed."""
import numpy as np
from scipy.special import expit


NAMES=['rank_hard','rank_recordings','rank_recent','rank_weak','rank_strong',
       'rank_legacy','rank_point','rank_probability','rank_average','rank_dispersion',
       'conditional_order']
TRAIN=NAMES[:7]+NAMES[-1:]


def logodds(p):
    p=np.asarray(p,dtype=float)
    if not ((p>=0.)&(p<=1.)).all():
        raise ValueError('Expected probabilities')
    q=p.clip(1.e-5,1.-1.e-5)
    return np.log(q)-np.log1p(-q)


def pairs(field,hour,y,base):
    """Match events to every eligible nonsplit from exactly the same image."""
    order=np.lexsort((hour,field))
    boundaries=np.flatnonzero((np.diff(field[order])!=0)|(np.diff(hour[order])!=0))+1
    chunks=[]
    for ids in np.split(order,boundaries):
        a,b=ids[y[ids]],ids[~y[ids]]
        n=len(b)
        if not len(a) or not n:
            continue
        risk=base[b]
        cut=np.partition(risk,9*n//10)[9*n//10]
        fraction=(n/10.-(risk>cut).sum())/(risk==cut).sum()
        hard=.5/n+5./n*((risk>cut)+fraction*(risk==cut))
        chunks.append((np.repeat(a,n),np.tile(b,len(a)),np.full(len(a)*n,1./n),np.tile(hard,len(a))))
    if not chunks:
        raise ValueError('No comparable splits')
    return tuple(np.concatenate(k) for k in zip(*chunks,strict=True))


def weighting(field,hour,w,hard,name):
    if name=='rank_hard':
        return hard
    if name=='rank_recordings':
        _,indices=np.unique(field,return_inverse=True)
        adj=w/np.bincount(indices,weights=w)[indices]
    elif name=='rank_recent':
        adj=w*np.exp2(hour.astype(float)/12.)
    else:
        return w
    return adj*(w.sum()/adj.sum())


def solve(x,offset,weight,ridge):
    """Damped Newton steps on strictly convex weighted logistic loss."""
    beta=np.zeros(x.shape[1])
    prior=ridge*np.eye(len(beta))
    def cost(b):
        return weight@np.logaddexp(0.,-offset-x@b)+.5*ridge*(b@b)
    for it in range(60):
        prob=expit(-offset-x@beta)
        gradient=ridge*beta-x.T@(weight*prob)
        if np.max(np.abs(gradient))<1.e-7:
            return beta
        curvature=weight*prob*(1.-prob)
        hessian=x.T@(curvature[:,None]*x)+prior
        step=np.linalg.solve(hessian,gradient)
        objective=cost(beta)
        for k in range(25):
            fraction=2.**(-k)
            trial=beta-fraction*step
            if cost(trial)<=objective-1.e-4*fraction*(gradient@step)+1.e-13*(1.+objective):
                beta=trial
                break
        else:
            raise ArithmeticError('Newton backtracking failed')
    raise ArithmeticError('Stationarity check failed')


def train(z,base,field,hour,y):
    if z.shape!=(len(y),10) or not base.shape==y.shape==field.shape==hour.shape or y.dtype!=bool:
        raise ValueError('Expected ten earlier risk columns and aligned pilot only')
    x=logodds(z)
    p=logodds(base)
    a,b,w,hard=pairs(field,hour,y,base)
    dx=x[a]-x[b]
    offset=p[a]-p[b]
    coefs={}
    for name in TRAIN:
        if name=='rank_point':
            sign=2.*y-1.
            xx=np.column_stack([x,np.ones(len(y))])*sign[:,None]
            coefs[name]=solve(xx,p*sign,np.ones(len(y)),32.)
        else:
            weights=weighting(field[a],hour[a],w,hard,name)
            ridge={'rank_weak':3.2,'rank_strong':320.}.get(name,32.)
            design=dx[:,:7] if name=='rank_legacy' else dx
            coefs[name]=solve(design,offset,weights,ridge)
    return coefs,dict(events=len(np.unique(a)),pairs=len(a),recordings=len(np.unique(field[a])),
                      total_events=int(y.sum()),pilot_rows=len(y))


def reorder(base,score,field,hour):
    if (not score.shape==base.shape==field.shape==hour.shape or not np.isfinite(score).all()
            or not ((base>=0.)&(base<=1.)).all()):
        raise ValueError('Expected valid risks and scores for each cell')
    # Both orders use an identical image prefix. Stable ties carry no label information.
    low_to_high=np.lexsort((base,hour,field))
    ordering=np.lexsort((base,score,hour,field))
    out=np.empty_like(base)
    out[ordering]=base[low_to_high]
    return out


def issue(z,base,adjusted,field,hour,coefs):
    """Issue from current inputs only. No response is a query argument."""
    x,p=logodds(z),logodds(base)
    risks={}
    for k,beta in coefs.items():
        score=p+x[:,:len(beta)]@beta[:10]
        if k=='rank_point':
            score+=beta[-1]
            risks['rank_probability']=expit(score)
        risks[k]=reorder(base,score,field,hour)
        if k=='conditional_order':
            risks['rank_dispersion']=reorder(adjusted,score,field,hour)
    risks['rank_average']=reorder(base,x.mean(1),field,hour)
    return np.column_stack([risks[name] for name in NAMES])
