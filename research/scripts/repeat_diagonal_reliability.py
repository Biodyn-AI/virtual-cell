"""Empirical reliability of four dose readings and a robust calibrated center forecast."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score

NAMES=['screen_anchor','without_detector','without_repair','constant_score','rotated',
       'unbounded_training','without_endpoints','symmetric','more_shrinkage','flank_reliability']


def bounds(x):
    return (0. if x.min()==0. else -np.inf,
            100. if x.max()==100. and 100*np.count_nonzero(x==100.)>=x.size else np.inf)


def context(x):
    """Leave this row out, match the other three coordinates, then estimate this one."""
    if len(x)<2 or x.shape[1]!=4 or not np.isfinite(x).all():
        raise ValueError('A screen requires two or more complete four-flank curves')
    bound=bounds(x)
    q=np.empty((len(x),4,3))
    for j in range(4):
        observed=x[:,np.arange(4)!=j]
        for start in range(0,len(x),128):
            rows=np.arange(start,min(start+128,len(x)))
            diff=observed[rows,None,:]-observed[None,:,:]
            d2=(diff**2).mean(2)
            d2[np.arange(len(rows)),rows]=np.inf
            kth=min(12,len(x)-1)-1
            bw2=np.maximum(25.,np.partition(d2,kth,axis=1)[:,kth])
            mass=np.exp(-.5*d2/bw2[:,None])
            neighbor=x[None,:,j]+np.clip(np.median(diff,axis=2),-10.,10.)
            order=np.argsort(neighbor,axis=1)
            cdf=np.take_along_axis(mass,order,axis=1).cumsum(1)
            for k,cut in enumerate((.2,.5,.8)):
                at=(cdf>=cut*cdf[:,[-1]]).argmax(1)
                column=order[np.arange(len(rows)),at]
                q[rows,j,k]=np.clip(neighbor[np.arange(len(rows)),column],*bound)
    return q


def center(x):
    return PchipInterpolator([-2.,-1.,1.,2.],x,axis=1)(0.)


def features(x,q,shift,bounded):
    """Make one row per possible affected position, without changing its context."""
    low,high=bounds(x)
    actual=x.ravel()
    perturbed=actual+shift
    if bounded:
        perturbed=np.clip(perturbed,low,high)
    rows=np.arange(len(actual))
    pos=rows%4
    curves=x[rows//4].copy()
    curves[rows,pos]=perturbed
    q20,median,q80=q.reshape(-1,3).T
    left=np.maximum(5.,median-q20)
    right=np.maximum(5.,q80-median)
    residual=perturbed-median
    z=residual/np.where(residual<0,left,right)
    restored=curves.copy()
    restored[rows,pos]=median
    delta=center(restored)-center(curves)
    v=np.column_stack([pos,perturbed,median,left,right,residual,abs(residual),z,abs(z),
        perturbed==low,perturbed==high,perturbed>100.,restored[:,1:3],np.diff(curves,axis=1),delta])
    return v,(perturbed!=actual) if shift!=0 else np.ones(len(rows),bool)


def examples(x,shifts,bounded,q=None):
    if q is None:
        q=context(x)
    rows=[]
    label=[]
    for shift in shifts:
        a,keep=features(x,q,shift,bounded)
        rows.append(a[keep])
        label.extend([shift]*int(keep.sum()))
    return np.vstack(rows),np.array(label)


def detector(screens,bounded,contexts=None):
    columns=[]
    labels=[]
    weights=[]
    for j,x in enumerate(screens):
        v,shift=examples(x,[0,12,-12,24,-24,48,-48],bounded,None if contexts is None else contexts[j])
        y=shift!=0.
        assert 0<y.sum()<len(y)
        weights.extend(np.where(y,.2/y.sum(),.8/(~y).sum())/len(screens))
        columns.append(v)
        labels.append(y)
    return ExtraTreesClassifier(n_estimators=128,max_depth=10,min_samples_leaf=24,
        max_features='sqrt',random_state=37901,n_jobs=1).fit(np.vstack(columns),
        np.concatenate(labels),sample_weight=np.array(weights))


def evaluate(model,x,q=None):
    v,_=features(x,context(x) if q is None else q,0,True)
    p=model.predict_proba(v)[:,1]
    return p.reshape(x.shape),v[:,-1].reshape(x.shape)


def challenge(model,x,q=None):
    v,shift=examples(x,[0,18,-18,36,-36],True,q)
    p=model.predict_proba(v)[:,1]
    clean=shift==0
    out=[]
    for name,positive in [('both',~clean),('up',shift>0),('down',shift<0)]:
        use=positive|clean
        weight=np.where(positive,.2/positive.sum(),.8/clean.sum())
        out.append(dict(direction=name,original=int(clean.sum()),perturbed=int(positive.sum()),
            auc=float(roc_auc_score(positive[use],p[use])),
            brier=float(weight[use]@((p[use]-positive[use])**2)),
            false_alarm=float(np.mean(p[clean]>=.5)),sensitivity=float(np.mean(p[positive]>=.5))))
    return out


def design(kind,x,p,delta,alternate):
    lo,hi=bounds(x)
    if kind=='constant_score':
        p=np.full_like(p,.2)
    if kind=='rotated':
        p=np.roll(p,1,axis=1)
    if kind=='without_detector':
        p=np.zeros_like(p)
    endpoint=8*np.column_stack([(x==lo).mean(1),(x==hi).mean(1),
                                np.clip((x-100.)/20.,0.,1.).mean(1)])
    if kind=='without_endpoints':
        endpoint[:]=0.
    alt=np.clip(alternate,-15.,15.)
    v=np.column_stack([np.full(len(x),4.),endpoint,alt,alt*p.max(1)])
    terms=p*np.clip(delta,-20.,20.)/np.maximum(p.sum(1,keepdims=True),1.)
    if kind=='without_repair':
        terms[:]=0.
    for block in (terms[:,1:3],terms[:,[0,3]]):
        if kind=='symmetric':
            v=np.column_stack([v,block.sum(1)])
        else:
            v=np.column_stack([v,np.maximum(0.,block).sum(1),np.minimum(0.,block).sum(1)])
    return v


def learn(x,residual,weights,ridge):
    """Strictly convex smooth absolute loss with Newton steps and backtracking."""
    center0=np.r_[np.zeros(6),np.full(x.shape[1]-6,.25)]
    def objective(beta):
        return weights@np.hypot(1.,x@beta-residual)+.5*ridge*np.sum((beta-center0)**2)
    beta=center0.copy()
    for _ in range(80):
        r=x@beta-residual
        norm=np.hypot(1.,r)
        gradient=x.T@(weights*r/norm)+ridge*(beta-center0)
        err=float(abs(gradient).max())
        if err<1.e-9:
            return beta,err
        hessian=x.T@((weights/norm**3)[:,None]*x)+ridge*np.eye(len(beta))
        assert np.linalg.eigvalsh(hessian)[0]>=ridge-1.e-10
        step=np.linalg.solve(hessian,gradient)
        scale=1.
        while objective(beta-scale*step)>objective(beta)-1.e-4*scale*(step@gradient)+1.e-14:
            scale*=.5
            assert scale>1.e-12
        beta-=scale*step
    raise ArithmeticError('Center regression did not reach stationarity')
