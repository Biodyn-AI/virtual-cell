"""Couple precursor synthesis to reversible RNA loss using an external time course."""
import numpy as np
from scipy import sparse
from .systems_elongation import mature, ramp, covariance
from .systems_setpoint import fit, response

MODES = ('processing','broad','no_rna','no_introns','no_exons','no_loss','pooled',
         'no_position','no_shared','no_simulation','rna_only','half_noise','double_noise',
         'shuffle','one_minute','five_minutes')
TIMES = np.array([20.,40.,60.,120.,240.,480.])


def operator(clock,times,delay,rate):
    """Filter piecewise linear knot deviations from rest, with a continuous lag."""
    if (np.any(rate<=0) or np.any(delay<0) or np.any(np.diff(clock)<=0)
            or clock[0]!=0 or max(times)>clock[-1] or min(times)<0):
        raise ValueError('Invalid delay, rates or clocks')
    elapsed = np.maximum(0.,times[None,:,None]-clock-delay[:,None,None])
    r = rate[:,None,None]
    segments = -np.diff(ramp(elapsed,r),axis=2)/np.diff(clock)
    w = np.zeros_like(elapsed)
    w[:,:,0] = -np.expm1(-rate[:,None]*elapsed[:,:,0])
    w[:,:,:-1] -= segments
    w[:,:,1:] += segments
    return w


def cascade(first,second,pre,rate):
    """Compose the precursor and mature kernels by partial fractions."""
    if np.min(abs(pre-rate))<1.e-8:
        raise ValueError('Distinct precursor and mature rates required')
    return (pre*second-rate[:,None,None]*first)/(pre-rate)[:,None,None]


def basis(t):
    return np.column_stack([(t/60)*np.exp(1-t/60),-np.expm1(-t/60)])


def sensitivity(clock,times,rate,mode):
    """Derivative of mature log abundance at rest for the two loss terms."""
    h=np.zeros((len(rate),11+3*len(times),2))
    if mode!='no_loss':
        h[:,11:11+len(times)] = operator(clock,times,np.zeros_like(rate),rate)@basis(clock)
    return h


def propagate(clock,times,fold,delay,pre,rate,loss):
    """Exact constant-loss solution plus a time-dependent correction."""
    precursor = mature(clock,fold,delay,np.full_like(rate,pre),times)
    direct = mature(clock,fold,delay,rate,times)
    if np.min(abs(pre-rate))<1.e-8:
        raise ValueError('Coincident rates')
    base = (pre*direct-rate*precursor)/(pre-rate)
    curve = base.copy()
    correction = np.zeros_like(rate)
    # Subtract the constant-loss equation. Only the difference requires stepping.
    for i,(dt,b) in enumerate(zip(np.diff(times),basis((times[1:]+times[:-1])/2),strict=True)):
        local = rate*np.exp2(-(loss@b))
        decay = -np.expm1(-local*dt)
        forcing = (rate-local)/local
        correction = correction*(1.-decay)+forcing*(
            base[i]*decay+(base[i+1]-base[i])*ramp(dt,local)/dt)
        curve[i+1] += correction
    if not (np.isfinite(curve).all() and (curve>0).all() and (precursor>0).all()):
        raise ArithmeticError('Nonpositive RNA concentration')
    return precursor,curve


def posterior(mean,kernel,op,y,noise,step,design):
    """Marginalize loss effects, then recover their conditional means."""
    cross = np.array([.25**2,.18**2])[None,:,None]*design.transpose(0,2,1)
    effective = noise+design@cross
    # The common component is fixed from the upstream nuclear fit.
    local = fit(mean,kernel,op,y,effective,sparse.csr_matrix((len(y),0)),step,'setpoint')
    valid = np.isfinite(y)
    error = np.where(valid,y-(op@local['starts'][:,:,None])[:,:,0],0.)
    r = effective*valid[:,None,:]*valid[:,:,None]+np.eye(y.shape[1])*(~valid)[:,:,None]
    loss = (cross@np.linalg.solve(r,error[:,:,None]))[:,:,0]
    return dict(starts=local['starts'],probability=local['probability'],loss=loss)


def measurements(panel,mode):
    """Use one aggregate intron response or two disjoint positional signals per gene."""
    ratios = panel['log2fc'][:,:,1:].copy()
    mask = np.isfinite(ratios[:,:,0])
    if not (np.isfinite(ratios)==mask[:,:,None]).all():
        raise ValueError('Partial clock coverage')
    for ch in range(4):
        if mask[ch].any():
            ratios[ch] -= np.median(ratios[ch,mask[ch]],axis=0)
    if mode=='shuffle':
        rng = np.random.default_rng(699)
        ids = np.arange(mask.shape[1])
        availability = (2**np.arange(4))@mask
        for group in np.unique(availability):
            members = np.flatnonzero(availability==group)
            ids[members] = rng.permutation(members)
    else:
        ids = np.arange(mask.shape[1])
    split = mask[2]&mask[3]&(mode!='pooled')
    fraction = np.column_stack([np.where(split,.25,.5),np.full(len(ids),.75)])
    y = np.full((len(ids),18),np.nan)
    r = np.broadcast_to(np.eye(18),(len(ids),18,18)).copy()
    for ch,admit,offset in [(0,mask[0],0),(1,mask[1]&~split,6),(2,split,6),(3,split,12)]:
        used = np.flatnonzero(admit)
        if not len(used):
            continue
        slot=slice(offset,offset+6)
        y[used,slot] = ratios[ch,used]
        deleted = panel['control_omissions'][ch,used,1:]
        centered = deleted-deleted.mean(2,keepdims=True)
        shared = (2./3)*(centered@centered.transpose(0,2,1))
        diag = np.arange(6)
        extra = panel['mad'][ch,used,1:]**2/panel['retained'][ch,used,None]
        floor = .13 if ch==0 else .20
        shared[:,diag,diag] = panel['variance'][ch,used,1:]+extra+floor**2
        r[used,slot,slot] = shared
    if mode in ('no_introns','no_rna'):
        y[:,6:] = np.nan
    if mode in ('no_exons','no_rna'):
        y[:,:6] = np.nan
    scale = {'half_noise':.5,'double_noise':2.}.get(mode,1.)
    return y[ids],r[ids]*scale**2,fraction[ids]

def infer(clock,baseline,shared,delay,rate,pre,op,y,noise,extra,mode,block=512):
    """Solve independent gene likelihoods in small batches at fixed network weights."""
    new,uncertainty,fraction=extra
    n = len(rate)
    out = dict(starts=np.empty_like(baseline),probability=np.empty((n,4)),loss=np.empty((n,2)))
    step = response(clock,'setpoint')
    kernel = covariance(clock)
    mean = np.zeros_like(baseline) if mode=='no_simulation' else baseline.copy()
    if mode not in ('no_shared','rna_only'):
        mean += shared[:,None]*step
    for start in range(0,n,block):
        part = slice(start,min(n,start+block))
        rates = rate[part]
        lags = delay[part]
        signals = np.column_stack([y[part],new[part]])
        if mode=='rna_only':
            signals[:,:11]=np.nan
        r = np.zeros((len(lags),29,29))
        r[:,:11,:11]=noise[part]
        r[:,11:,11:]=uncertainty[part]
        precursors = np.full_like(rates,pre)
        a = operator(clock,TIMES,lags,precursors)
        b = operator(clock,TIMES,lags,rates)
        exonic = cascade(a,b,pre,rates)
        channels = [op[part],exonic]
        for position in fraction[part].T:
            lag = np.zeros_like(lags) if mode=='no_position' else lags*position
            channels.append(operator(clock,TIMES,lag,precursors))
        h = np.concatenate(channels,axis=1)
        evidence = posterior(mean[part],kernel,h,signals,r,step,sensitivity(clock,TIMES,rates,mode))
        for key in out:
            out[key][part] = evidence[key]
    return out
