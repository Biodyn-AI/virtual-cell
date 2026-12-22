"""Calibrate two division signals and their concurrent changes in within-image rank."""
import numpy as np
from scipy.optimize import root
from scipy.special import expit,logit
from scipy.stats import rankdata

METHODS=tuple('alarm_'+s for s in ('current','linear','rotated','average','rank','intact',
                                  'equal','weak','strong','zero','joint'))


def design(field,hours,link,risk):
    """Keep earlier and current predictions in a common training period."""
    n=len(field)
    if (hours.shape!=(n,) or risk.shape!=(n,2) or link.shape!=(n,) or link.dtype.kind!='i'
            or link.min() < -1 or link.max()>=n or not (0<=risk.min()<=risk.max()<=1)):
        raise ValueError('Require aligned two-signal probabilities and valid predecessor indices')
    available=link>=0
    j=link[available]
    if (np.any(field[available]!=field[j]) or np.any(hours[available]!=hours[j]+2)
            or len(j)!=len(np.unique(j))):
        raise ValueError('Require reciprocal links two hours apart in one recording')
    available&=hours!=36
    ranks=np.empty((n,2))
    order=np.lexsort((hours,field))
    boundary=(np.diff(hours[order])!=0)|(np.diff(field[order])!=0)
    wrong=link.copy()
    for block in np.split(order,np.flatnonzero(boundary)+1):
        ranks[block]=(2*rankdata(risk[block],axis=0)-1)/len(block)-1
        rows=block[available[block]]
        wrong[rows]=np.roll(link[rows],1)
    p=risk.mean(1).clip(1.e-5,.99999)
    odds=logit(risk.clip(1.e-5,.99999))
    current=np.column_stack([np.ones(n),(logit(p)/4).clip(-2,2),p,ranks,
                             ((odds[:,0]-odds[:,1])/4).clip(-2,2),available])

    def extend(previous):
        change=np.zeros_like(ranks)
        change[available]=ranks[available]-ranks[previous[available]]
        up=np.maximum(change.min(1),0.)
        down=np.maximum(-change.max(1),0.)
        history=np.column_stack([change,up,down])
        return np.column_stack([current,history,history*p[:,None]])

    return extend(link),extend(wrong),p


def fit(x,p,y,field,penalty,tilt):
    """Newton updates with a separate root solve of the penalized score equations."""
    _,index,counts=np.unique(field,return_inverse=True,return_counts=True)
    wt=1./counts[index]
    if tilt:
        wt*=p*(1.-p)
    wt*=len(p)/wt.sum()
    offset=logit(p)
    beta=np.zeros(x.shape[1])
    ridge=penalty*np.eye(len(beta))
    for _ in range(40):
        prob=expit(offset+x@beta)
        gradient=x.T@(wt*(prob-y))+penalty*beta
        if np.max(abs(gradient))<1.e-9:
            break
        hessian=x.T@((wt*prob*(1.-prob))[:,None]*x)+ridge
        beta-=np.linalg.solve(hessian,gradient)
    else:
        raise ArithmeticError('Newton score did not converge')

    def check(theta):
        odds=(p/(1-p))*np.exp(x@theta)
        return (wt*(odds/(1+odds)-y))@x+penalty*theta

    alternative=root(check,np.zeros_like(beta),method='hybr',options={'xtol':1.e-10})
    gap=float(np.max(abs(alternative.x-beta)))
    if not (gap<1.e-8 and np.max(abs(check(alternative.x)))<1.e-7):
        raise ArithmeticError('Independent fit disagreed')
    return beta,gap


def forecasts(field,hours,link,risk,y):
    if (len(y)==0 or len(y)>=len(hours) or not np.isin(y,[0,1]).all()
            or hours[:len(y)].max()+2!=36 or hours[len(y):].min()!=36):
        raise ValueError('Only early measured responses are eligible')
    x,wrong,p=design(field,hours,link,risk)
    core=x[:,:7]
    average=np.column_stack([core,x[:,7:9].mean(1),x[:,11:13].mean(1)])
    variants=[core,x[:,[0,1,2,3,4,5,6,7,8,11,12]],wrong,average,
              np.column_stack([core,x[:,[7,11]]]),np.column_stack([core,x[:,[8,12]]]),x,x,x,x]
    fitted={}
    probabilities=[]
    n=len(y)
    maximum=0.
    for name,cov in zip(METHODS[:-2]+METHODS[-1:],variants,strict=True):
        ridge={'alarm_weak':16.,'alarm_strong':256.}.get(name,64.)
        coef,gap=fit(cov[:n],p[:n],y,field[:n],ridge,name!='alarm_equal')
        maximum=max(maximum,gap)
        fitted[name]=coef.tolist()
        if name=='alarm_joint':
            probabilities.append(expit(logit(p[n:])+core[n:]@coef[:7]))
        probabilities.append(expit(logit(p[n:])+cov[n:]@coef))
    return np.column_stack(probabilities),dict(coefficients=fitted,maximum_gap=maximum,fit_rows=n,
            linked_early=int(x[:n,6].sum()),linked_late=int(x[n:,6].sum()))
