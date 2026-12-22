"""Calibrate two-hour split forecasts from known birth and sister history."""
import numpy as np
from scipy.optimize import root
from scipy.special import expit,logit
from scripts.repeat_live_frame import views

METHODS=tuple('synchrony_'+k for k in ('age','constant','sister','combined','raw','global',
                                       'rotated','weak','strong','removed','joint'))


def features(x):
    age,known,visible,divided,since=x[:,[1,2,5,6,7]].T
    band=(age>=8).astype(int)+(age>=16).astype(int)
    age_group=np.eye(4)[known.astype(int)*(band+1)]
    sister=np.column_stack([visible,divided*(since<=2),divided*(since>2)])
    return age_group,sister


def rotate(field,hour,ids):
    """Previous row within the same recording and hour, wrapping at the first."""
    order=np.lexsort((ids,hour,field))
    boundary=np.flatnonzero(np.r_[True,(np.diff(field[order])!=0)|(np.diff(hour[order])!=0)])
    previous=np.roll(order,1)
    previous[boundary]=order[np.r_[boundary[1:],len(order)]-1]
    result=np.empty_like(order)
    result[order]=previous
    return result


def fit(x,offset,field,y,penalty):
    """Fit penalized log odds by Newton iterations and check the score independently."""
    _,idx,counts=np.unique(field,return_inverse=True,return_counts=True)
    wt=len(y)/(len(counts)*counts[idx])
    w=np.zeros(x.shape[1])
    ridge=2.*penalty
    for _ in range(50):
        eta=offset+x@w
        p=expit(eta)
        grad=x.T@(wt*(p-y))+ridge*w
        if np.max(abs(grad))<1.e-9:
            break
        h=x.T@((wt*p*(1.-p))[:,None]*x)+ridge*np.eye(len(w))
        delta=np.linalg.solve(h,grad)
        # Backtrack if the undamped step would increase the loss.
        loss=wt@(np.logaddexp(0.,eta)-y*eta)+penalty*(w@w)
        for _ in range(40):
            v=w-delta
            trial=offset+x@v
            if wt@(np.logaddexp(0.,trial)-y*trial)+penalty*(v@v)<=loss+1.e-10:
                break
            delta*=.5
        w=v
    def score(beta):
        log_odds=offset+np.einsum('ij,j->i',x,beta)
        residual=1./(1.+np.exp(-log_odds))-y
        return np.einsum('ij,i->j',x,wt*residual)+ridge*beta
    alternative=root(score,np.zeros_like(w),options={'xtol':1.e-10})
    gap=max(np.max(abs(score(w))),np.max(abs(score(alternative.x))),np.max(abs(w-alternative.x)))
    if not np.isfinite(gap) or gap>1.e-7:
        raise ArithmeticError('Unverified logistic correction')
    return w,float(gap)


def forecasts(z,x,field,ids,y):
    n=len(y)
    if (len(z)!=len(x) or z.shape[1:]!=(4,) or len(field)!=len(x) or len(ids)!=len(x)
            or n==0 or n>=len(x) or np.any(~np.isfinite(x)) or np.any(~np.isfinite(z))
            or z.min()<0 or z.max()>1 or not np.isin(y,[0,1]).all()
            or not np.isin(x[:n,0],np.arange(24,36,2)).all()
            or not np.isin(x[n:,0],np.arange(36,48,2)).all()):
        raise ValueError('Require ordered pilot blocks and completed early labels only')
    age,sister=features(x)
    prior=views(z,x[:,2])[0][:,0]
    raw=z[:,2:].mean(1).clip(1.e-5,.99999)
    combined=np.column_stack([sister[:,0],sister[:,1:].sum(1)])
    full=np.column_stack([age,sister])
    rotated=sister[rotate(field,x[:,0],ids)]
    versions=(age,full,sister,np.column_stack([age,combined]),full,np.ones((len(x),1)),
              np.column_stack([age,rotated]),full,full,full)
    outcomes=[]
    checks={}
    gap=0.
    for j,design in enumerate(versions):
        name=METHODS[j if j<9 else -1]
        prob=raw if j==4 else prior
        offset=logit(prob)
        if j!=1:
            design=np.column_stack([design,design*(prob[:,None]-.25)])
        penalty={7:2.,8:32.}.get(j,8.)
        weights,error=fit(design[:n],offset[:n],field[:n],y,penalty)
        checks[name]=dict(weights=weights.tolist(),error=error)
        gap=max(gap,error)
        if j==9:
            masked=weights.copy()
            masked[[4,5,6,11,12,13]]=0.
            outcomes.append(expit(offset[n:]+design[n:]@masked))
        pred=expit(offset[n:]+design[n:]@weights)
        odds=(prob[n:]/(1.-prob[n:]))*np.exp(np.sum(design[n:]*weights,axis=1))
        np.testing.assert_allclose(pred,odds/(1.+odds),rtol=0.,atol=2.e-13)
        outcomes.append(pred)
    return np.column_stack(outcomes),dict(fits=checks,maximum_gap=gap)
