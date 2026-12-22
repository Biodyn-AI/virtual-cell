"""Source-only RNA forecasts from a nonlinear promoter and RNA state model."""
import hashlib

import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc

from .systems_triangulation import LAB, Source, center, prepare

VARIANTS = ('response','mean','discrete','uniform','gaussian','no_anchor','source_mean',
            'synthesis','degradation','recovery','immediate','common','shuffled','step',
            'noiseless_clock')


# Load SciPy's direction numbers once before the restricted source-file audit.
_GRID = qmc.Sobol(9,scramble=True,seed=633).random_base2(8)
_GRID.flags.writeable = False
if hashlib.sha256(_GRID.tobytes()).hexdigest()!='4365212ffdd4a55d52797ce8909c63c48b751bc0a4c458e29ba86d62f47f2855':
    raise ArithmeticError('Sobol histories differ from the verified grid')


def points():
    return _GRID


def classes():
    route = points()[:,7]
    return np.r_[0,1+(route>=.5).astype(int)+(route>=.75)]


def activation(history,minutes,step,variant):
    """Advance the available, active and refractory promoter pools together."""
    mix,threshold,lag,on_time,off_time = points().T[:5]
    threshold = .1+.7*threshold
    lag = -np.expm1(-step/90**lag)
    exit_on = -np.expm1(-step/(4*30**on_time))
    recover = -np.expm1(-step/(15*24**off_time))
    grid = (np.arange(round(minutes/step))+.5)*step
    cap = np.maximum(1.e-12,history[history[:,0]<=300,1:].max(0))
    signals = np.column_stack([np.interp(grid,history[:,0],v) for v in history[:,1:].T])
    signals = np.maximum(0.,signals)/cap
    if variant=='step':
        signals[:] = 1.
    available = np.ones_like(mix)
    active,refractory,signal = np.zeros((3,len(mix)))
    trajectory = np.empty((len(grid),len(mix)))
    for i,(erk,akt) in enumerate(signals):
        drive = mix*erk+(1-mix)*akt
        change = (drive**2/(drive**2+threshold**2)-signal)*lag
        enter = -available*np.expm1(-step*(signal+.5*change)/3.)
        signal += change
        leave = active*exit_on
        reset = refractory*recover
        trajectory[i] = active+.5*(enter-leave)
        active += enter-leave
        if variant=='recovery':
            available += leave-enter
        else:
            available += reset-enter
            refractory += leave-reset
    if (np.min([available,active,refractory])<0. or
            not np.allclose(available+active+refractory,1.,rtol=0.,atol=2.e-13)):
        raise ArithmeticError('Promoter mass drift')
    return trajectory


def evolve(stock,source,removal,rate,step):
    return stock+(source/removal-stock)*(-np.expm1(-step*rate*removal))


def simulations(history,times,clocks,variant,step=1.):
    """Batched processing and clearance at positive relative concentrations."""
    times = np.asarray(times)
    if (np.any(times<0) or not np.allclose(times/step,np.rint(times/step)) or
            np.any(np.asarray(clocks)<=0) or np.any(np.diff(history[:,0])<=0)):
        raise ValueError('Invalid kinetic inputs')
    minutes,indices = np.unique(times,return_inverse=True)
    delay,half = np.asarray(clocks).T[:,:,None]
    u = points()
    strength = .15*40**u[:,5]*np.where(u[:,6]>=.5,1.,-1.)
    synthesis = np.choose(classes()[1:]-1,[1.,0.,.5])
    if variant!='noiseless_clock':
        half = half*(.25*8**u[:,8])
    rate = np.log(2)/half
    active = activation(history,minutes[-1],step,variant)
    precursor = np.ones((len(clocks),len(u)))
    mature = np.ones_like(precursor)
    out = np.zeros((len(clocks),len(u)+1,len(minutes)))
    save = {round(t/step):j for j,t in enumerate(minutes)}
    for i,fraction in enumerate(active,1):
        signal = strength*fraction
        production = np.exp2(signal*synthesis)
        removal = np.exp2(signal*(synthesis-1.))
        if variant=='immediate':
            influx = production
        else:
            updated = evolve(precursor,production,1.,1./delay,step)
            influx = .5*(precursor+updated)
            precursor = updated
        mature = evolve(mature,influx,removal,rate,step)
        if i in save:
            out[:,1:,save[i]] = np.log2(mature)
    if not np.isfinite(out).all():
        raise ArithmeticError('Invalid RNA state')
    return out[:,:,indices]


def evidence(source,curves,gaussian):
    """Relative likelihood. All omitted constants are identical across histories."""
    y = source.y/source.gain[:,None]
    valid = np.isfinite(y)
    m = y.shape[1]
    error = source.covariance/source.gain[:,None,None]**2+.04**2*(1.+np.eye(m))
    error *= valid[:,:,None]&valid[:,None,:]
    j = np.arange(m)
    error[:,j,j] += ~valid
    delta = np.where(valid[:,None,:],y[:,None,:]-curves,0.)
    q = np.sum((delta@np.linalg.inv(error))*delta,axis=2)
    if gaussian:
        return -.5*q
    return -.5*(5+valid.sum(1,keepdims=True))*np.log1p(q/5)


def posterior(score,groups,variant):
    """Estimate four group masses with one pseudo-observation per eligible type."""
    mask = np.ones(4,bool)
    if variant in ('synthesis','degradation'):
        mask[1:] = False
        mask[1 if variant=='synthesis' else 2] = True
    counts = np.bincount(groups)
    membership = np.eye(4)[groups]
    # EM needs only four type likelihoods. Normalize in log space across allowed types.
    base = np.where(mask[groups],score-np.log(counts[groups]),-np.inf)
    likelihood = np.exp(base-base.max(1,keepdims=True))
    reduced = likelihood@membership
    mass = mask.astype(float)
    if variant!='uniform':
        for _ in range(40):
            prob = reduced*mass
            mass = mask+(prob/prob.sum(1,keepdims=True)).sum(0)
    weights = likelihood*mass[groups]
    return weights/weights.sum(1,keepdims=True)


def location(values,weights,variant):
    if variant=='mean':
        return np.sum(weights*values,axis=1)
    if variant=='discrete':
        order = np.argsort(values,axis=1)
        j = (np.cumsum(np.take_along_axis(weights,order,axis=1),axis=1)>=.5).argmax(1)
        i = np.arange(len(j))
        return values[i,order[i,j]]
    lower,upper = values.min(1),values.max(1)
    for _ in range(30):
        mid = .5*(lower+upper)
        below = np.sum(weights*ndtr((mid[:,None]-values)/.15),axis=1)<.5
        lower = np.where(below,mid,lower)
        upper = np.where(below,upper,mid)
    return .5*(lower+upper)


def clock_pairs(delay,half):
    def nearest(x,grid):
        return np.asarray(grid)[np.abs(np.log(np.asarray(x)[:,None]/grid)).argmin(1)]
    return np.column_stack([nearest(delay,[2,4,8,16,32,64,120]),
                            nearest(half,[30,60,120,240,480,960,1920,3840])])


def forecast(training,gains,anchor,query,history,delay,half,technical):
    labs = sorted({LAB[key] for key in training})
    n = len(half)
    if (len(labs)!=2 or set(training)!={k for k in LAB if LAB[k] in labs}
            or np.any(np.asarray(delay)<=0) or np.any(np.asarray(half)<=0)):
        raise ValueError('Expected two whole programs and positive clocks')
    fit = np.ones(n,bool)
    sources = prepare(training,gains,technical,fit)
    sources['anchor'] = Source(np.array([120]),center(anchor[:,None],fit),
                               np.full((n,1,1),.16**2),np.full(n,.6))
    times = np.unique(np.concatenate([query]+[s.times for s in sources.values()]))
    clocks,idx = np.unique(clock_pairs(delay,half),axis=0,return_inverse=True)
    ids = np.asarray(idx).ravel()
    groups = classes()

    def assess(bank,indices,variants):
        curves = {k:bank[:,:,np.searchsorted(times,s.times)] for k,s in sources.items()}

        def likelihood(gaussian=False):
            parts = {}
            for key,source in sources.items():
                lab = LAB.get(key,'anchor')
                width = .25 if key=='anchor' else 1./sum(LAB.get(k)==lab for k in sources)
                scores = evidence(source,curves[key][indices],gaussian)
                parts[lab] = parts.get(lab,0.)+width*scores
            return parts

        def predict(score,mode):
            w = posterior(score,groups,mode)
            return np.column_stack([location(bank[indices,:,j],w,mode)
                                    for j in np.searchsorted(times,query)])

        parts = likelihood()
        all_scores = sum(parts.values())
        for mode in variants:
            if mode=='source_mean':
                value = .5*sum(predict(parts[k],mode) for k in labs)
            elif mode=='no_anchor':
                value = predict(sum(parts[k] for k in labs),mode)
            elif mode=='gaussian':
                value = predict(sum(likelihood(True).values()),mode)
            else:
                value = predict(all_scores,mode)
            out['pulse_'+mode] = value

    out = {}
    bank = simulations(history,times,clocks,'response')
    assess(bank,ids,VARIANTS[:9])
    assess(bank,np.random.default_rng(1633).permutation(ids),['shuffled'])
    assess(simulations(history,times,[[16.,240.]],'response'),np.zeros(n,int),['common'])
    for variant in ('recovery','immediate','step','noiseless_clock'):
        assess(simulations(history,times,clocks,variant),ids,[variant])
    if len(out)!=len(VARIANTS) or not all(v.shape==(n,len(query)) and np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError('Incomplete pulse forecasts')
    return out
