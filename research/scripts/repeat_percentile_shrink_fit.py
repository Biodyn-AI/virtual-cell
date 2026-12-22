"""Study 336. Cross-validated convex mixing of regularized 193-column estimates."""
from itertools import product
import numpy as np
from scipy.linalg import cho_factor, cho_solve

ARMS=['shrink_fixed4','shrink_common','shrink_single','shrink_no_feedback','shrink_no_prior','shrink_fit']
SMALL=np.array(list(product((.25,1,16),(1,4,256),(1,4,256))))
GRID=np.array([(*base,*pair) for base in SMALL for pair in product((.25,1,4,256),repeat=2)])
FAMILY=np.r_[np.zeros(71,int),np.ones(44,int),np.full(66,2),np.tile([3,4],6)]


def penalties(params):
    if (params.ndim!=2 or params.shape[1] not in (3,5) or not np.isfinite(params).all()
            or np.min(params)<=0):
        raise ValueError('Expected positive penalty factors for three or five groups')
    groups=FAMILY[FAMILY<params.shape[1]]
    return params[:,groups]*np.where(groups==0,1e-6,1e-4)


def ridges(gram,params):
    """Solve each constrained fit and independently check all stationarity equations."""
    if gram.shape!=(193,193) or not np.isfinite(gram).all():
        raise ValueError('Finite 193-column residual products required')
    penalty=penalties(params)
    n=penalty.shape[1]
    matrix=gram[:n,:n]
    fixed=(np.arange(n)<71).astype(float)
    fits=np.zeros((len(params),193))
    for j,p in enumerate(penalty):
        factor=cho_factor(matrix+np.diag(p),check_finite=False)
        direction=cho_solve(factor,fixed,check_finite=False)
        fits[j,:n]=direction/direction[:71].sum()
    derivative=fits[:,:n]@matrix+penalty*fits[:,:n]
    np.testing.assert_allclose(derivative,derivative[:,[0]]*fixed,atol=2e-12,rtol=0.)
    np.testing.assert_allclose(fits[:,:71].sum(1),1.,atol=2e-13,rtol=0.)
    return fits


def penalized(risk,anchor):
    """For unit-sum mixtures, add a quarter of the held squared change from anchor."""
    return risk+.25*(risk-risk[:,[anchor]]-risk[[anchor],:]+risk[anchor,anchor])


def mix(risk,start):
    """Frank-Wolfe on the simplex. Subtract the initial risk to improve precision."""
    matrix=.5*(risk+risk.T)-risk[start,start]
    weights=np.zeros(len(matrix))
    weights[start]=1.
    for update in range(513):
        linear=matrix@weights
        best=int(linear.argmin())
        gap=2*float(weights@linear-linear[best])
        if gap<=1.e-11 or update==512:
            return weights,max(0.,gap),update
        direction=-weights
        direction[best]+=1.
        curvature=float(direction@matrix@direction)
        step=1. if curvature<=0 else min(1.,gap/(2*curvature))
        weights+=step*direction


def select(risk,grid,small):
    """The first three controls, then no feedback, no prior and the nominee."""
    n=len(grid)
    unit=int(np.flatnonzero((grid==1).all(1))[0])
    fixed=int(np.flatnonzero((grid==[1,4,4,4,4]).all(1))[0])
    common=np.flatnonzero((grid[:,0]==1)&(grid[:,1:]==grid[:,[1]]).all(1))
    reduced=n+int(np.flatnonzero((small==1).all(1))[0])
    prior=penalized(risk,unit)
    mixture=np.zeros((len(ARMS),len(risk)))
    mixture[0,fixed]=1.
    mixture[2,prior.diagonal()[:n].argmin()]=1.
    gaps=np.zeros(len(ARMS))
    steps=np.zeros(len(ARMS),int)
    for index,base,allowed,objective in (
            (1,unit,common,prior),
            (3,reduced,np.arange(n,len(risk)),penalized(risk,reduced)),
            (4,unit,np.arange(n),risk),
            (5,unit,np.arange(n),prior)):
        initial=int(np.flatnonzero(allowed==base)[0])
        mixture[index,allowed],gaps[index],steps[index]=mix(objective[np.ix_(allowed,allowed)],initial)
    np.testing.assert_allclose(mixture.sum(1),1.,rtol=0.,atol=1.e-12)
    if mixture.min()<0 or mixture[-1]@prior@mixture[-1]>prior[unit,unit]+1.e-12:
        raise ValueError('Invalid mixture or failure to improve the validation objective')
    return mixture,unit,gaps,steps


def nested(history,receiver,*,grid=GRID,small=SMALL):
    """Only site-specific products and their keys enter, never historical calibrations."""
    if receiver is not None and receiver not in history:
        raise ValueError('Unknown outer receiver')
    sites=[site for site in history if site!=receiver]
    if len(sites)<3:
        raise ValueError('At least three source sites required')
    def refit(training):
        gram=np.mean([history[k] for k in training],axis=0)
        return np.vstack([ridges(gram,grid),ridges(gram,small)])
    folds=[[s for s in sites if s!=held] for held in sites]
    validation=[]
    for held,sources in zip(sites,folds,strict=True):
        inner=refit(sources)
        validation.append(inner@history[held]@inner.T)
    risk=np.mean(validation,axis=0)
    mixture,unit,gaps,steps=select(risk,grid,small)
    full=refit(sites)
    weights=mixture@full
    norms=np.stack([np.linalg.norm(weights[:,FAMILY==j],axis=1) for j in range(5)],axis=1)
    return dict(training=sites,inner_sources=folds,names=ARMS,weights=weights,baseline=full[unit],
                mixtures=mixture,grid=grid,reduced_grid=small,group_norms=norms,gaps=gaps,steps=steps,
                cv_baseline=np.array([r[unit,unit] for r in validation]),
                cv_losses=np.array([np.diag(mixture@r@mixture.T) for r in validation]),
                cv_single=np.array([r.diagonal() for r in validation]),
                cv_risk=risk)
