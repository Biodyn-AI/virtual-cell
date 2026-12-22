"""Study 845. Semi-relaxed transport over complete, paired antibody profiles."""
import numpy as np
from scipy.spatial.distance import cdist

from scripts import five_expected_rank as rank
from scripts.repeat_five_slopes import BASE, PENALTY, nested, score_error
from scripts.repeat_percentile_projection import project

VARIANTS=('unpriced','hard','forced','visible','evidence','marginal','broken','joint')
METHODS=tuple('transport_'+key for key in ('direct',*VARIANTS))


def solve(kernel,alpha=.1,tau=2.):
    """Allocate query mass across whole profiles. Only measured columns incur KL."""
    if (kernel.ndim!=2 or 0 in kernel.shape or not np.isfinite(kernel).all()
            or kernel.min()<=0 or not 0<=alpha<1 or tau<0):
        raise ValueError('Invalid reference kernel')
    n,m=kernel.shape
    b=(1-alpha)/m
    power=1. if np.isinf(tau) else tau/(1+tau)
    scale=np.ones(m)
    for it in range(1,5001):
        row=1./(alpha+b*(kernel@scale))
        proposed=(n/(row@kernel))**power
        gap=np.max(abs(np.log(proposed/scale)))
        if gap<2.e-11:
            break
        scale=proposed
    else:
        raise ArithmeticError('Column scaling did not converge')
    plan=b*row[:,None]*kernel*scale
    dust=alpha*row
    usage=plan.mean(0)
    # Derive stationarity from final probabilities, independent of the update.
    balance=np.log(usage/b)
    station=balance if np.isinf(tau) else np.log(scale)+tau*balance
    err=max(gap,abs(station).max(),abs(plan.sum(1)+dust-1.).max())
    if not err<1.e-9:
        raise ArithmeticError('Transport optimum not certified')
    return plan,dust,dict(unmatched=float(dust.mean()),usage_cv=float(usage.std()/usage.mean()),
                          residual=float(err),iterations=it)


def position(p):
    avg=p.mean(0)
    return avg.cumsum(1)-.5*avg


def evidence(p,bins):
    pos=position(p)
    smooth=np.exp(-.5*((pos[:,:,None]-pos[:,None,:])/.1)**2)
    blurred=p.transpose(1,0,2)@smooth
    relative=blurred/np.maximum(1.e-12,blurred.mean(1,keepdims=True))
    lookup=np.log(.1+.9*relative)
    return np.stack([lookup[m][:,j] for m,j in enumerate(bins.T)])


def posterior(p,bins,plan,dust):
    """One plan shares reference assignments across all six proteins."""
    cells=np.eye(65)[bins].reshape(len(bins),-1)
    return (plan@cells).reshape(p.shape)+p*dust[:,None,None]


def features(p,conditional,dust,concentration):
    if (conditional.min()<0 or np.max(abs(conditional.sum(2)-1.))>=1.e-10):
        raise ArithmeticError('Unnormalized transported mass')
    initial=position(p)
    pos=position(conditional)
    value=(conditional*pos).sum(2)
    shifted=(conditional*initial).sum(2)
    delta=value-(p*initial).sum(2)
    variance=(conditional*(pos-value[:,:,None])**2).sum(2)
    disagreement=np.sqrt(np.mean(delta**2,axis=1,keepdims=True))
    terms=(dust,concentration,variance,conditional[:,:,0],disagreement)
    return rank.center(np.stack([value,shifted,*[delta*t for t in terms]],axis=-1))


def transform(x,y,query,cdf):
    if (x.shape!=(128,5) or y.shape!=(128,6) or query.shape!=(len(cdf),5)
            or not len(cdf) or cdf.shape!=(len(cdf),6,64)
            or any(t.dtype.kind not in 'iu' or t.min()<0 for t in (x,y,query))
            or not 0<=cdf.min()<=cdf.max()<=1):
        raise ValueError('Invalid query, reference or curve')
    p=np.diff(cdf,axis=2,prepend=0.,append=1.)
    if p.min() < -1.e-12:
        raise ValueError('Decreasing probability curve')
    p=np.maximum(p,0.)
    p/=p.sum(2,keepdims=True)
    visible=np.log1p(np.vstack([x,query]).astype(float))
    z=((visible-visible.mean(0))/np.maximum(.25,visible.std(0))).clip(-3,3)
    distance=cdist(z[128:],z[:128],'sqeuclidean')/8.
    bins=np.searchsorted(rank.GRID,y)
    log=evidence(p,bins)
    all_scores=.5*log.sum(0)-distance
    columns=[]
    diagnostics={}
    for mode in VARIANTS:
        use=bins
        score=all_scores
        if mode=='visible':
            score=-distance
        if mode=='evidence':
            score=.5*log.sum(0)
        if mode=='broken':
            use=np.stack([np.roll(seq,1+17*m) for m,seq in enumerate(bins.T)],axis=1)
            score=.5*evidence(p,use).sum(0)-distance
        if mode=='marginal':
            mass=np.empty_like(p)
            dust=np.empty(p.shape[:2])
            strength=np.empty_like(dust)
            diagnostics[mode]=[]
            for m,prob in enumerate(log):
                plan,unmatched,info=solve(np.exp((.5*prob-distance).clip(-6,6)))
                diagnostics[mode].append(info)
                dust[:,m]=unmatched
                strength[:,m]=(plan*plan).sum(1)
                mass[:,m]=posterior(p[:,[m]],bins[:,[m]],plan,unmatched)[:,0]
        else:
            alpha=0. if mode in ('hard','forced') else .1
            tau={'unpriced':0.,'hard':np.inf}.get(mode,2.)
            plan,d,info=solve(np.exp(score.clip(-6,6)),alpha,tau)
            diagnostics[mode]=[info]
            mass=posterior(p,use,plan,d)
            dust=d[:,None]
            strength=(plan*plan).sum(1,keepdims=True)
        columns.append(features(p,mass,dust,strength))
    return project(columns[-1][:,:,0]+.5),np.stack(columns,axis=2),diagnostics


def fit(grams,exclude):
    """First reproduce the complete 831 design, then add one transport arm at a time."""
    if exclude is not None and exclude not in grams:
        raise ValueError('Missing cohort')
    training=np.stack([g for key,g in grams.items() if key!=exclude])
    base=np.r_[BASE,127:181,199:224]
    prior=np.r_[PENALTY[BASE],np.full(20,1.e-5),np.full(34,1.e-4),np.full(13,1.e-5),np.full(12,1.e-4)]
    weights=np.zeros((9,6,280))
    peak=0.
    for i in range(len(weights)):
        ids=base if i==0 else np.r_[base,224+7*(i-1)+np.arange(7)]
        penalty=prior if i==0 else np.r_[prior,np.full(2,1.e-5),np.full(5,1.e-4)]
        cols=np.r_[ids,280]
        block=training[:,:,cols,:][:,:,:,cols]
        b,a,d=nested(block,penalty,16,64)
        error=score_error(block,penalty,16,64,b,a,d)
        if not error<1.e-10:
            raise ArithmeticError('Nested ridge mismatch')
        peak=max(peak,error)
        weights[i][:,ids]=b+a
    return weights,peak
