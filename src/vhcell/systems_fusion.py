"""Source-specific conditional distributions for calibrated RNA predictions."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.ensemble import ExtraTreesRegressor

from . import systems_pulse as pulse
from .systems_noise import interpolate
from .systems_triangulation import LAB, center, fits, prepare, programs

CHANNELS = ['ATAC_growth','ATAC_low_EGF','H3K4me3','H3K27ac','H3K4me1','H3K27me3','H3K9me3']
GRID = np.linspace(-5.,5.,121)


def annotations(chrom,clocks,panel,native):
    genes = chrom['genes']
    if (len(set(genes))!=len(genes) or not np.array_equal(genes,clocks['genes'])
            or not np.array_equal(chrom['channels'],CHANNELS)
            or len(set(panel))!=len(panel) or not set(panel)<=set(genes)):
        raise ValueError('Mismatched gene atlas')
    index = {g:i for i,g in enumerate(genes)}
    rows = np.array([index[g] for g in panel])
    available = chrom['available'][rows]

    def channel(key):
        overlap = chrom[key][rows]
        if (np.any(overlap<0) or np.any(overlap>2001)
                or not np.all(np.isfinite(overlap[available]))):
            raise ValueError('Invalid peak coverage')
        return np.where(available,overlap/2001.,-1.)

    def rates(key):
        x = clocks[key][rows]
        if np.any(np.isinf(x)) or np.any(x<=0):
            raise ValueError('Invalid half-time')
        return np.where(np.isnan(x),native,x)

    marks = channel('overlap_bp')
    permuted = marks.copy()
    rng = np.random.default_rng(1636)
    for pattern in np.unique(available,axis=0):
        indices = np.flatnonzero(np.all(available==pattern,axis=1))
        permuted[indices] = marks[rng.permutation(indices)]
    half = rates('rna_half_min')
    absent = np.full_like(marks,-1.)
    return dict(response=(half,marks),no_pulse=(half,marks),no_chromatin=(half,absent),
                upstream=(half,channel('upstream_bp')),shuffle_chromatin=(half,permuted),
                no_stability=(native,marks),shuffle_stability=(rates('rna_shuffle_min'),marks),
                basic=(native,absent),no_anchor=(half,marks))


def leaf_distribution(train,query,bins,size):
    """Average empirical conditional laws, with unit mass in each visited leaf."""
    out = np.zeros((len(query),size))
    for leaf,target in zip(train.T,query.T,strict=True):
        if target.max()>leaf.max():
            raise ValueError('Empty training leaf')
        totals = np.bincount(leaf*size+bins,minlength=(int(leaf.max())+1)*size).reshape(-1,size)
        counts = totals.sum(1)
        if np.any(counts[target]==0):
            raise ValueError('Empty training leaf')
        out += totals[target]/counts[target,None]
    return out/train.shape[1]


def smooth(prob):
    y = gaussian_filter1d(prob,1.5,axis=-1,mode='constant')
    return .99*y/y.sum(-1,keepdims=True)+.01/len(GRID)


def combine(a,b,c,exponent):
    y = (a*b)**exponent/c**(2*exponent-1)
    return y/y.sum(-1,keepdims=True)


def median(p):
    cumulative = p.cumsum(-1)
    i = (cumulative>=.5).argmax(-1)
    mass = np.take_along_axis(p,i[...,None],axis=-1)[...,0]
    above = np.take_along_axis(cumulative,i[...,None],axis=-1)[...,0]-.5
    return .15*np.sinh(GRID[i]+(.5-above/mass)/12.)


def direction(x,y,fit):
    """If there are two training labels, pool them under common features only."""
    features,targets = [],[]
    for target in y if isinstance(y,list) else [y]:
        keep = fit[:,None]&np.isfinite(target)
        features.append(x[keep])
        targets.append(target[keep])
    train = np.vstack(features)
    z = np.arcsinh(np.concatenate(targets)/.15)
    estimator = ExtraTreesRegressor(n_estimators=80,max_features=.7,max_depth=14,
        min_samples_leaf=24,bootstrap=False,n_jobs=1,random_state=636)
    estimator.fit(train,z)
    q = x[~fit]
    bins = np.clip(np.rint(12*z+60),0,120).astype(int)
    laws = leaf_distribution(estimator.apply(train),estimator.apply(q.reshape(-1,q.shape[-1])),
                             bins,len(GRID))
    return smooth(laws).reshape(*q.shape[:2],len(GRID))


def label(blocks,query):
    curves = [interpolate(s.y/s.gain[:,None],s.times,query) for s in blocks]
    n = np.sum([np.isfinite(s.y).any(1) for s in blocks],axis=0)
    return sum(curves)/np.where(n>0,n,np.nan)[:,None]


def simulator(history,times,delay,half):
    axis = np.unique(times)
    pairs,idx = np.unique(pulse.clock_pairs(delay,half),axis=0,return_inverse=True)
    bank = pulse.simulations(history,axis,pairs,'response')
    return bank,np.ravel(idx),axis


def simulated(blocks,fit,query,bank,indices,axis):
    """Condition the history bank on one donor and fit only its training genes."""
    def evaluate(source):
        curves = bank[:,:,np.searchsorted(axis,source.times)]
        return pulse.evidence(source,curves[indices],False)

    scores = sum(evaluate(s) for s in blocks)/len(blocks)
    groups = pulse.classes()
    membership = np.eye(4)[groups]
    # The compressed matrix has four columns, one per mechanistic response type.
    train = scores[fit]-np.log(np.bincount(groups)[groups])
    reduced = np.exp(train-train.max(1,keepdims=True))@membership
    prior = np.ones(4)
    for _ in range(40):
        prob = reduced*prior
        prior = (prob/prob.sum(1,keepdims=True)).sum(0)+1.
    log_weight = scores + np.log(prior[groups]/np.bincount(groups)[groups])
    weights = np.exp(log_weight-log_weight.max(1,keepdims=True))
    weights /= weights.sum(1,keepdims=True)
    out = np.empty((len(indices),len(query),7))
    out[:,:,:4] = (weights@membership)[:,None,:]
    for j,k in enumerate(np.searchsorted(axis,query)):
        y = bank[indices,:,k]
        pred = np.sum(weights*y,axis=1)
        out[:,j,4] = pred
        out[:,j,5] = np.sqrt(np.sum(weights*(y-pred[:,None])**2,axis=1))
        out[:,j,6] = np.sum(weights*(y>0),axis=1)
    return out

def observed(blocks,query):
    """Build a fixed view of source trajectories independently of all labels."""
    n = len(blocks[0].y)
    shape = n,len(query)
    columns,locations = [],[]
    for s in blocks:
        x = s.y/s.gain[:,None]
        sd = np.sqrt(np.diagonal(s.covariance,axis1=1,axis2=2))/s.gain[:,None]
        for field in (np.nan_to_num(x),np.isfinite(x),sd,s.gain[:,None]):
            columns.extend(np.broadcast_to(v[:,None],shape) for v in field.T)
        times = np.r_[query*.5,query,query*2,np.full(len(query),120.)]
        before,now,after,late = np.split(interpolate(x,s.times,times),4,axis=1)
        columns.extend([before,now,after,late,now-before,after-now,before*now,now*after])
        locations.append(now)
    return np.stack(columns,axis=-1),np.mean(locations,axis=0)


def distributions(laws):
    a,b,c = laws
    joint = combine(a,b,c,.85)
    return {'response':median(joint),'first':median(a),'second':median(b),'common':median(c),
            'mixture':median(.5*(a+b)),'geometric':median(combine(a,b,c,.5)),
            'product':median(combine(a,b,c,1.)),'mean':joint@(.15*np.sinh(GRID))}


def forecast(training,gains,anchor,query,history,delay,half,technical,contexts):
    n = len(half)
    labs = {LAB[k] for k in training}
    if (len(labs)!=2 or set(training)!={k for k in LAB if LAB[k] in labs}
            or np.any(query<=0) or np.any(delay<=0)):
        raise ValueError('Invalid source split or clocks')
    order = programs(training)
    times = np.concatenate([query]+[s[1] for s in training.values()])
    banks = {h.tobytes():simulator(history,times,delay,h) for h in
             (contexts[k][0] for k in ('response','no_stability','shuffle_stability'))}
    forecasts = {}
    shape = n,len(query)
    for fit in fits(n,636):
        sources = prepare(training,gains,technical,fit)
        programs_in = [[sources[k] for k in keys] for keys in order]
        y = [label(s,query) for s in programs_in]
        raw = [observed(s,query) for s in programs_in]
        simulated_views = {}
        wolfer = center(anchor[:,None],fit)[:,0]/.6
        for name,(h,chromatin) in contexts.items():
            external = wolfer if name!='no_anchor' else np.full(n,np.nan)
            base = np.column_stack([np.log(delay),np.log(h),chromatin,np.nan_to_num(external),
                                    np.nan_to_num(abs(external)),np.isfinite(external)])
            common = np.concatenate([np.broadcast_to(np.log(query)[None,:,None],shape+(1,)),
                np.broadcast_to(base[:,None,:],shape+(base.shape[1],))],axis=2)
            laws = []
            for j,(obs,now) in enumerate(raw):
                key = h.tobytes(),j
                if key not in simulated_views:
                    simulated_views[key] = simulated(programs_in[j],fit,query,*banks[key[0]])
                sim = simulated_views[key]
                aux = np.stack([np.nan_to_num(now*external[:,None]),
                                np.nan_to_num(now-external[:,None])],axis=-1)
                mechanism = np.concatenate([sim,(now*sim[:,:,4])[:,:,None],
                                            (now-sim[:,:,4])[:,:,None]],axis=-1)
                if name in ('no_pulse','basic'):
                    mechanism[:] = 0.
                x = np.concatenate([common,obs,aux,mechanism],axis=-1)
                laws.append(direction(x,y[1-j],fit))
            laws.append(direction(common,y,fit))
            if name=='response':
                values = distributions(laws)
            else:
                values = {name:median(combine(*laws,.85))}
            for key,curve in values.items():
                forecasts.setdefault('fusion_'+key,np.full(shape,np.nan))[~fit] = curve
    if len(forecasts)!=16 or any(not np.isfinite(v).all() for v in forecasts.values()):
        raise ArithmeticError('Incomplete conditional forecasts')
    return forecasts
