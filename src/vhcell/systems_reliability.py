"""Study 668. Reference-informed RNA shrinkage and uncertain translation."""
from dataclasses import replace
import numpy as np
from scipy import sparse
from .systems_renewal import predict

WIDTHS = np.array([0.,.05,.15,.45,1.35,4.05])
CONTROLS = ('reliability','conservative','responsive','equal_weight','quality_weight',
            'reverse_weight','mean_only','uncorrected','no_shared','strong_prior',
            'unrouted','native_clock','shuffle_clock','daily_clock','no_reference',
            'transcript_ref','conserved_ref','triple_ref','matched_ref','prior_655',
            'linear_raw','linear_centered')


def spread(x):
    return max(.02,float(np.median(np.abs(x-np.median(x)))/.67449))


def moments(x,sigma,widths=WIDTHS):
    """Empirical Gaussian mixture. Account for within- and between-component variance."""
    if not np.isfinite(sigma) or sigma<=0 or not np.isfinite(x).all():
        raise ValueError('Positive finite standard deviation and finite residuals required')
    sizes = widths**2+sigma**2
    fraction = widths**2/sizes
    exponent = -.5*(x[:,None]**2/sizes+np.log(sizes))
    likelihood = np.exp(exponent-exponent.max(1,keepdims=True))
    prior = np.full(len(widths),1./len(widths))
    weights = prior
    def update(w):
        p = likelihood*w
        return p/p.sum(1,keepdims=True)
    for _ in range(40):
        weights = (update(weights).sum(0)+prior)/(len(x)+1)
    p = update(weights)
    conditional = x[:,None]*fraction
    mean = (p*conditional).sum(1)
    var = (p*((conditional-mean[:,None])**2+sigma**2*fraction)).sum(1)
    return mean,var


def posterior(y,shared,known,ref,scale=.25):
    valid = np.isfinite(y)
    if (known.dtype!=bool or ref.dtype!=bool or any(v.shape!=y.shape for v in (known,ref,shared))
            or np.isinf(y).any() or not np.isfinite(shared).all() or (valid&ref).sum()<100):
        raise ValueError('Invalid or insufficient reference genes')
    s,h = spread(y[valid]),spread(y[ref&valid])
    quality = max(0.,1.-(h/s)**2)
    prior = scale*shared
    residual = y-np.nanmedian(y)-prior
    mean = np.zeros_like(y,dtype=float)
    var = np.zeros_like(mean)
    errors = []
    for group in (known,~known):
        ids = valid&group
        if not ids.any():
            continue
        sigma = max(.02,min(.95*spread(residual[ids]),.9*h))
        # Exact null evidence is a point mass. The mixture pseudocount alone
        # should not manufacture uncertainty and hence a nonlinear response.
        if residual[ids].any():
            mean[ids],var[ids] = moments(residual[ids],sigma)
        mean[ids] += prior[ids]
        errors.append(sigma)
    return dict(mean=mean,variance=var,quality=quality,scale=s,reference=h,errors=errors)


def matched(ref,chrom,known,valid):
    rng = np.random.default_rng(668)
    mask = np.zeros(len(valid),bool)
    for group in np.unique(chrom):
        for state in (True,False):
            ids = np.flatnonzero(valid&(chrom==group)&(known==state))
            mask[ids] = rng.permutation(ref[ids])
    return mask


def nodes(mean,variance):
    if (variance<0).any() or not np.isfinite([mean,variance]).all():
        raise ValueError('Invalid posterior variance')
    delta = np.sqrt(3*variance)
    return np.stack([mean,mean-delta,mean+delta]),np.array([2/3,1/6,1/6])


def branch(mean,variance,valid,c,q,graph,steps):
    loc,w = nodes(mean,variance)
    def weighted(occupancy):
        def simulate(z):
            return np.log2(predict(np.clip(z,-6.,6.),c,occupancy,graph,steps))
        if not variance.any():
            total = simulate(loc[0])
        else:
            total = sum(v*simulate(z) for z,v in zip(loc,w,strict=True))
        return np.where(valid,total-np.median(total[valid]),0.)
    return .5*weighted(q),weighted(q*0.)


def forecasts(y,shared,old,known,chrom,flags,c,protein,shuffled,q,graph,steps=128,wait=lambda:None):
    valid = np.isfinite(y)
    if flags.shape!=(len(y),4) or flags.dtype!=bool or old.shape!=y.shape:
        raise ValueError('Missing reference or prior RNA field')
    zero = np.zeros_like(y)
    centered = np.where(valid,y-np.nanmedian(y),0.)
    ref = flags[:,0]
    post = posterior(y,shared,known,ref)
    clocks = replace(c,protein=protein)
    def both(z,v,clock=clocks,links=graph,n=steps):
        wait()
        return branch(z,v,valid,clock,q,links,n)
    def mix(pair,w):
        return (1.-w)*pair[0]+w*pair[1]
    d = post['quality']
    w = np.sqrt(d)
    m,v = post['mean'],post['variance']
    pair = both(m,v)
    primary = mix(pair,w)
    precision = float(abs(mix(both(m,v,n=2*steps),w)-primary).max())
    if not np.isfinite(precision) or precision>=.001:
        raise ArithmeticError('Unstable predicted changes')
    bank = dict(reliability=primary,conservative=pair[0],responsive=pair[1],
                equal_weight=mix(pair,.5),quality_weight=mix(pair,d),reverse_weight=mix(pair,1-w),
                mean_only=mix(both(m,zero),w),uncorrected=mix(both(centered,zero),w))
    for label,scale in [('no_shared',0.),('strong_prior',1.)]:
        alt = posterior(y,shared,known,ref,scale)
        bank[label] = mix(both(alt['mean'],alt['variance']),w)
    bank['unrouted'] = mix(both(m,v,links=sparse.csr_matrix(graph.shape)),w)
    for label,p in [('native_clock',c.protein),('shuffle_clock',shuffled),('daily_clock',np.full_like(m,1440.))]:
        bank[label] = mix(both(m,v,clock=replace(c,protein=p)),w)
    info = {k:a for k,a in post.items() if not isinstance(a,np.ndarray)}
    info.update(weight=float(w),precision=precision,controls={})
    selections = dict(no_reference=valid,transcript_ref=flags[:,1],conserved_ref=flags[:,2],
                      triple_ref=flags[:,3],matched_ref=matched(ref,chrom,known,valid))
    for label,mask in selections.items():
        alt = posterior(y,shared,known,mask)
        weight = np.sqrt(alt['quality'])
        bank[label] = mix(both(alt['mean'],alt['variance']),weight)
        info['controls'][label] = dict(weight=float(weight),n=int((mask&valid).sum()))
    bank['prior_655'] = mix(both(old,zero),w)
    bank['linear_raw'] = (.05+.20*w)*np.where(valid,y,0.)
    bank['linear_centered'] = (.05+.20*w)*centered
    if tuple(bank)!=CONTROLS:
        raise ValueError('Incomplete prior or ablations')
    return bank,info,post
