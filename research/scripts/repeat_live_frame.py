"""Adapt division forecasts to earlier images with similar cell populations."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from scipy.spatial.distance import cdist

from scripts.repeat_live_switch import simplex_fit

METHODS=tuple('frame_'+k for k in ('global','rotated','birth','context','source_only',
                                    'rate_only','wide','narrow','weak','strong','joint'))


def views(z,birth):
    """Eligible cells from one recording and one decision time only."""
    b,r,ranked,intact=z.T
    s=.5*(ranked+intact)
    shift=logit(r.clip(1.e-5,.99999))-logit(b.clip(1.e-5,.99999))
    raw=np.column_stack([s,ranked,intact,s,s])
    probs=expit(logit(raw.clip(1.e-5,.99999))+shift[:,None]*np.array([.5,.5,.5,0.,1.]))
    features=[birth.mean(),np.log1p(len(s)),shift.mean(),(s/(s+b)).mean(),
              (abs(ranked-intact)/(ranked+intact+.00001)).mean(),(s>.1).mean()]
    return probs,features


def local_weights(kernel,gram,rhs,mass,n,penalty):
    """Use one quadratic per early image to avoid rescanning cells for each fit."""
    a=kernel*(n/(kernel@mass))[:,None]
    p=rhs.shape[1]
    eye=np.eye(p)
    g=(a@gram.reshape(len(mass),-1)).reshape(-1,p,p)+penalty*eye
    v=a@rhs+penalty*eye[0]
    w=np.stack([simplex_fit(h,r,np.ones((1,p))) for h,r in zip(g,v,strict=True)])
    # For any feasible solution, its linearized improvement toward the best
    # simplex vertex is an upper bound on the possible reduction in error.
    gradient=2.*(np.einsum('ijk,ik->ij',g,w)-v)
    gap=(np.sum(gradient*w,axis=1)-gradient.min(1)).max()
    if gap>1.e-7 or not np.isfinite(gap):
        raise ArithmeticError('Uncertified local fit')
    return w,float(gap)


def images(z,fields,hours,birth):
    # Sorting by recording then clock also specifies the reassignment control.
    groups,ix=np.unique(np.column_stack([fields,hours]),axis=0,return_inverse=True)
    order=ix.argsort(kind='stable')
    probs=np.empty((len(ix),5))
    features=[]
    for block in np.split(order,np.flatnonzero(np.diff(ix[order]))+1):
        probs[block],row=views(z[block],birth[block])
        features.append(row)
    return groups,ix,probs,np.array(features)


def verify(w,train,test,x,y,wt,labels,q,group,estimate):
    """Independently replay selected clocks from cell rows and ordinary squared distances."""
    largest=error=0.
    for j in np.unique(labels[:,1]):
        k=np.flatnonzero(labels[:,1]==j)[0]
        distance=np.mean((train-test[k])**2,axis=1)
        mass=wt*(.05+.95*np.exp(-distance/2.))
        mass*=len(y)/mass.sum()
        center=np.eye(5)[0]
        def objective(a):
            residual=x@a-y
            diff=a-center
            return float((residual*mass)@residual+.25*(diff@diff)),2*x.T@(mass*residual)+.5*diff
        check=minimize(objective,center,method='SLSQP',jac=True,bounds=[(0.,1.)]*5,
                       constraints={'type':'eq','fun':lambda a:a.sum()-1.,'jac':lambda a:np.ones(5)},
                       options={'ftol':1.e-12,'maxiter':500})
        if not check.success or abs(check.fun-objective(w[k])[0])>1.e-6:
            raise ArithmeticError('Independent objective failed')
        largest=max(largest,float(abs(w[k]-check.x).max()))
        error=max(error,float(abs(q[group==k]@check.x-estimate[group==k]).max()))
    return largest,error


def forecasts(z,field,hours,birth,y):
    n=len(y)
    if (z.shape!=(len(hours),4) or field.shape!=hours.shape or birth.shape!=hours.shape
            or not (0<=z.min()<=z.max()<=1) or z[:,0].min()<=0 or not np.isin(birth,[0,1]).all()
            or y.shape!=(n,) or not np.isin(y,[0,1]).all()
            or not np.array_equal(np.unique(hours[:n]),np.arange(24,36,2))
            or not np.array_equal(np.unique(hours[n:]),np.arange(36,48,2))):
        raise ValueError('Require forward risks at exact clocks, positive pilot rate and early labels only')
    blocks,i,x,raw=images(z[:n],field[:n],hours[:n],birth[:n])
    images_late,j,q,later=images(z[n:],field[n:],hours[n:],birth[n:])
    mean=raw.mean(0)
    scale=np.maximum(raw.std(0),[.1,.25,.25,.05,.05,.02])
    train=((raw-mean)/scale).clip(-4.,4.)
    test=((later-mean)/scale).clip(-4.,4.)
    _,idx,counts=np.unique(field[:n],return_inverse=True,return_counts=True)
    wt=1./counts[idx]
    mass=np.bincount(i,weights=wt)
    gram=np.zeros((len(raw),5,5))
    rhs=np.zeros((len(raw),5))
    np.add.at(gram,i,x[:,:,None]*x[:,None,:]*wt[:,None,None])
    np.add.at(rhs,i,x*(wt*y)[:,None])
    rotated=train.copy()
    for unit in np.unique(blocks[:,0]):
        ids=blocks[:,0]==unit
        rotated[ids]=np.roll(train[ids],1,axis=0)

    def distances(a,b):
        return cdist(a,b,metric='sqeuclidean')/a.shape[1]

    dist=distances(test,train)
    gaps=[]
    fitted=[]
    def estimate(d,cols=(0,1,2,3,4),penalty=.25):
        kernel=.05+.95*np.exp(-.5*d)
        w,gap=local_weights(kernel,gram[:,cols][:,:,cols],rhs[:,cols],mass,n,penalty)
        fitted.append(w)
        gaps.append(gap)
        return np.sum(q[:,cols]*w[j],axis=1)

    estimates=[estimate(0.*dist),estimate(distances(test,rotated)),
               estimate(distances(test[:,:1],train[:,:1])),estimate(distances(test[:,1:],train[:,1:])),
               estimate(dist,(0,1,2)),estimate(dist,(0,3,4)),estimate(dist/4),estimate(4*dist),
               estimate(dist,penalty=.0625),estimate(dist,penalty=1.),estimate(dist)]
    check,error=verify(fitted[-1],train[i],test,x,y,wt,images_late,q,j,estimates[-1])
    if max(check,error)>1.e-5:
        raise ArithmeticError('Independent mixture weights disagree')
    diagnostic=dict(maximum_gap=max(gaps),maximum_weight_error=check,maximum_probability_error=error,
                    early_images=len(raw),
                    query_images=len(test),mean_weights={k:w.mean(0).tolist() for k,w in zip(METHODS,fitted,strict=True)})
    return np.column_stack(estimates).clip(0,1),diagnostic
