"""Finite posterior over two hidden single-drug curves and their common gain."""
from itertools import combinations_with_replacement
import numpy as np
from scipy.special import ndtr


LEVELS=np.array([0,10,20,30,40,50,60,70,75,80,85,90,94,97,100],float)
CODES=np.asarray(list(combinations_with_replacement(range(len(LEVELS)),3)))[:,::-1]
CURVES=LEVELS[CODES]
MARGINAL=np.eye(len(LEVELS))[CODES].reshape(len(CURVES),-1)
GAIN=np.arange(70,151,5,dtype=float)/100.
MODES=('full','exact','unit','fixed')


def require(ok,why):
    if not ok:raise ValueError(why)


def initial(mode):
    require(mode in MODES,'Unknown latent model')
    gains=np.ones(1) if mode=='unit' else GAIN
    p=np.exp(-np.square(np.log(gains)/np.array([[.09],[.14]]))/2.)/gains
    pi=np.exp((CURVES[:,2]-CURVES[:,0])/30.)*np.prod(1.+4.*np.exp(-.5*((100.-CURVES)/10.)**2),axis=1)
    return gains,pi/pi.sum(),p/p.sum(1,keepdims=True)


def probability(y,means,bounded):
    """Mixture density, replaced by mass for left- and right-censored readings."""
    def part(sd):
        z=(y-means)/sd
        density=np.exp(-.5*z*z)/(sd*np.sqrt(2.*np.pi))
        return np.where(bounded&(y==100.),ndtr(-z),np.where(bounded&(y==0.),ndtr(z),density))
    return .93*part(5.5)+.07*part(16.5)


def evidence(x,flag,gains,censor):
    require(x.shape==(len(x),2,3) and np.isfinite(x).all() and len(x) and
            flag.shape==(len(x),) and np.isin(flag,[0,1]).all(),'Invalid measurements or screen flags')
    table=probability(x[...,None,None],gains[:,None]*LEVELS,((flag==0)&censor)[:,None,None,None,None])
    like=np.ones((len(x),2,len(gains),len(CURVES)))
    for dose in range(3):
        like*=table[:,:,dose,:,:][...,CODES[:,dose]]
    scale=like.max((2,3),keepdims=True)
    require((scale>0.).all(),'Observed values outside numerical range')
    # One common factor per measured curve cancels from every posterior.
    return like/scale


def joint(like,flag,pi,p):
    marginal=like@pi
    require((marginal>0.).all(),'Impossible exposure')
    weights=marginal[:,0]*marginal[:,1]*p[flag.astype(int)]
    total=weights.sum(1,keepdims=True)
    require((total>0.).all(),'Missing joint evidence')
    return marginal,weights/total,float(np.log(total).sum())


def learn(like,flag,prior_curve,prior_gain,iters):
    """Shared curve masses and separate gain masses, with fixed pseudocounts."""
    pi,p=prior_curve.copy(),prior_gain.copy()
    trace=[]
    design=like.reshape(-1,len(pi))
    for k in range(iters+1):
        marginal,gain,value=joint(like,flag,pi,p)
        trace.append(value+48.*(prior_curve@np.log(pi))+24.*(prior_gain*np.log(p)).sum())
        if k==iters:break
        exposures=(gain[:,None,:]/marginal).reshape(-1)
        counts=pi*(exposures@design)
        require(abs(counts.sum()-2.*len(like))<1.e-7,'Expected count mismatch')
        pi=(48.*prior_curve+counts)/(48.+2.*len(like))
        totals=24.*prior_gain.copy()
        np.add.at(totals,flag.astype(int),gain)
        p=totals/totals.sum(1,keepdims=True)
    require(not iters or np.diff(trace).min()>-1.e-7,'Posterior update decreased objective')
    return pi,p,trace


def statistics(mass,values):
    order=np.argsort(values)
    cum=np.cumsum(mass[:,order],axis=1)
    require(abs(cum[:,-1]-1.).max()<1.e-9,'Unnormalized posterior')
    q=values[order[(cum>=.5).argmax(1)]]
    m=mass@values
    s=np.sqrt(np.maximum(0.,mass@(values**2)-m*m))
    return np.column_stack((m,q,s))


def posterior(like,flag,pi,p,gains):
    """Marginalize each agent given gain before integrating their reported product."""
    marginal,shared,_=joint(like,flag,pi,p)
    conditional=(like*pi)/marginal[...,None]
    curves=(conditional.reshape(-1,len(pi))@MARGINAL).reshape(len(like),2,len(gains),3,len(LEVELS))
    latent=np.broadcast_to(np.outer(LEVELS,LEVELS)/100.,(len(gains),len(LEVELS),len(LEVELS)))
    raw=(gains[:,None,None]*latent).ravel()
    out=np.empty((len(like),3,3,6))
    for i,j in np.ndindex(3,3):
        a,b=curves[:,0,:,i,:,None],curves[:,1,:,j,None,:]
        mass=(shared[:,:,None,None]*(a*b)).reshape(len(like),-1)
        for group in (0,1):
            rows=flag==group
            if rows.any():
                out[rows,i,j,:3]=statistics(mass[rows],raw if group else raw.clip(max=100.))
        out[:,i,j,3:]=mass@np.stack([raw,latent.ravel(),raw>=100.],axis=1)
    require(np.isfinite(out).all(),'Invalid posterior')
    return out


def forecast(x,flag,g,pi,p,mode):
    require(mode in MODES and flag.shape==(len(x),) and np.isin(flag,[0.,.5,1.]).all(),
            'Invalid reporting regime')
    if np.any(flag==.5):
        low=forecast(x,np.floor(flag),g,pi,p,mode)
        high=forecast(x,np.ceil(flag),g,pi,p,mode)
        return .5*(low+high)
    return posterior(evidence(x,flag,g,mode!='exact'),flag,pi,p,g)
