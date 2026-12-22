"""Shared pulse covariance from products between independently recorded RNA programs."""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import nnls
from scipy.special import ndtr,softmax
from scripts import trajectory1053_issue as prior

pulse = prior.pulse
sources,RECEIVERS = prior.sources,prior.RECEIVERS
NAMES = ['1061.'+s for s in ('shared','zero_mean','parent','empirical','mean','linear',
              'diagonal','no_aux_read','self','old_scale','unit','half','large','flat')]
SETTINGS = ['shared','zero_mean','parent','empirical','diagonal','self','old_scale','unit']
STATES = np.array([(s,n,p*r) for s,p in zip([.04,.6,5.,20.],[.51,.40,.08,.01])
                              for n,r in zip([.65,2.,12.],[.85,.14,.01])])


def basis(t):
    x = np.asarray(t)[:,None]/np.array([36.,110.,250.])
    return np.column_stack([x*x*np.exp(2.-2.*x),-np.expm1(-np.asarray(t)/40.)])


def factors(empirical,overlap,t,g,within):
    """Fit nonnegative shared variances. Weight each pair of programs equally."""
    x = basis(t)
    design,rhs = [],[]
    for i in np.unique(g):
        for j in np.unique(g):
            if (i!=j if within else i>=j):
                continue
            a,b = np.nonzero(np.equal.outer(g,[i])&np.equal.outer([j],g)&(overlap>=16))
            if within:
                a,b = a[a<b],b[a<b]
            if len(a)==0:
                continue
            w = np.sqrt(overlap[a,b]/overlap[a,b].sum())
            design.append(w[:,None]*x[a]*x[b])
            rhs.append(w*empirical[a,b])
    design.append(.01*np.eye(4))
    rhs.append(np.zeros(4))
    return nnls(np.vstack(design),np.concatenate(rhs))[0]


def noise(empirical,t,g,variance):
    b = basis(t)
    residual = empirical-(b*variance)@b.T
    result = np.zeros_like(residual)
    for k in np.unique(g):
        ix = np.ix_(g==k,g==k)
        values,vectors = np.linalg.eigh(residual[ix])
        # Do not let a nearly singular direction masquerade as a precise time point.
        result[ix] = (vectors*values.clip(min=.04**2))@vectors.T+.05*np.diag(np.diag(empirical[ix]))
    return result


def estimate(y,t,g,within=False,diagonal=False):
    radius = 6.*np.maximum(.17,np.nanmedian(abs(y),axis=0)/.67449)
    clean = np.nan_to_num(np.clip(y,-radius,radius))
    valid = np.isfinite(y).astype(float)
    overlap = valid.T@valid
    empirical = clean.T@clean/np.maximum(overlap,1.)
    variance = factors(empirical,overlap,t,g,within)
    r = noise(empirical,t,g,variance)
    if diagonal:
        r = np.diag(np.diag(r))
    return np.where(valid,clean,np.nan),(variance,r)


def posterior(y,t,g,q,params,states=STATES,mean=False):
    """Condition the scale mixture, then invert its marginal CDF for absolute loss."""
    var,r = params
    b = basis(np.r_[t,q])
    shared = (b*var)@b.T
    s,n,prob = states.T
    valid = np.isfinite(y)
    groups,index = np.unique(valid,axis=0,return_inverse=True)
    med = np.zeros((len(y),len(q)))
    avg = med.copy()
    for i,mask in enumerate(groups):
        k = np.flatnonzero(mask)
        if not len(k):
            continue
        take = np.flatnonzero(index==i)
        yy = y[np.ix_(take,k)]
        cov = s[:,None,None]*shared[np.ix_(k,k)]+n[:,None,None]*r[np.ix_(k,k)]
        cross = s[:,None,None]*shared[k,len(t):]
        sign,ld = np.linalg.slogdet(cov)
        assert np.all(sign==1)
        alpha = np.linalg.solve(cov,np.broadcast_to(yy.T,(len(states),*yy.T.shape)))
        score = np.log(prob)-.5*(ld+np.einsum('kij,ji->jk',alpha,yy))
        p = softmax(score,axis=1)
        mu = np.einsum('kij,kiq->jkq',alpha,cross)
        avg[take] = np.einsum('jk,jkq->jq',p,mu)
        if mean:
            med[take] = avg[take]
            continue
        v = s[:,None]*np.diag(shared)[len(t):]-np.sum(cross*np.linalg.solve(cov,cross),1)
        inv = 1./np.sqrt(v.clip(min=1.e-12))
        # A mixture median lies between the smallest and largest component medians.
        lo,hi = mu.min(1),mu.max(1)
        for _ in range(40):
            mid = .5*(lo+hi)
            cdf = (p[:,:,None]*ndtr((mid[:,None]-mu)*inv)).sum(1)
            lo,hi = np.where(cdf<.5,mid,lo),np.where(cdf>=.5,mid,hi)
        med[take] = .5*(lo+hi)
    return med,avg


def decode(y,t,g,q,within=False,diagonal=False,all_modes=True):
    clean,params = estimate(y,t,g,within,diagonal)
    med,avg = posterior(clean,t,g,q,params)
    if not all_modes:
        return med[None],params
    linear,_ = posterior(clean,t,g,q,params,states=np.ones((1,3)),mean=True)
    masked = clean.copy()
    masked[:,g==g.max()] = np.nan
    no_aux,_ = posterior(masked,t,g,q,params)
    return np.stack([med,avg,linear,no_aux]),params


def issue(root,receiver,pin):
    pulse.lock(root,'issue',pin)
    genes,minutes,means = prior.priors()
    y,t,g = prior.training(receiver,genes)
    q = np.array([15,40,90,180,300] if receiver=='Kiselev' else [20,30,40,60,120,240])
    source = sources(receiver)
    np.testing.assert_array_equal(t[g==g.max()],[120])
    original = y*np.array([1. if key=='GSE69822' else .6 for key in source])[g]
    it,iq = np.searchsorted(minutes,t),np.searchsorted(minutes,q)
    np.testing.assert_array_equal(minutes[it],t)
    np.testing.assert_array_equal(minutes[iq],q)
    result,variance,blocks = {},[],[]
    for k in SETTINGS:
        j = SETTINGS.index(k) if k in SETTINGS[:4] else 0
        mu = means[j]*(.25/.65)
        scale = .6 if k=='old_scale' else 1. if k=='unit' else .40
        wolfer = .6 if k=='old_scale' else 1.
        denom = np.array([wolfer if key==prior.AUX else 1. if key=='GSE69822' else scale
                          for key in source])[g]
        unit = 1. if receiver=='Kiselev' else scale
        pred,(v,r) = decode(original/denom-mu[it].T,t,g,q,within=k=='self',
                            diagonal=k=='diagonal',all_modes=k=='shared')
        variance.append(v)
        blocks.append(r)
        forecast = unit*(mu[iq].T+pred)
        result[k] = forecast[0]
        if k=='shared':
            result['mean'],result['linear'],result['no_aux_read'] = forecast[1:]
        print(receiver,k,v,flush=True)
    result.update(half=.5*result['shared'],large=1.5*result['shared'],flat=np.zeros_like(result['shared']))
    forecasts = np.stack([result[name.split('.')[1]] for name in NAMES])
    assert np.isfinite(forecasts).all() and forecasts.shape==(14,19301,len(q))
    path = root/(receiver+'.npz')
    with path.open('xb') as f:
        np.savez_compressed(f,genes=genes,minutes=q,models=NAMES,sources=source,
                   source_times=t,groups=g,predictions=forecasts,variance=variance,noise=blocks)
    print(receiver,pulse.digest(path),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]),*sys.argv[2:])
