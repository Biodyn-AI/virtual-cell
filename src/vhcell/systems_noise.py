"""Empirical Bayes transfer of RNA changes with shared-baseline observation noise.

Only completed source assays are accepted. The caller must enforce lab separation.
"""
import numpy as np
from scipy.special import ndtr, softmax

from . import systems_mixture

NAMES = ('noise_mean', 'noise_low_share', 'noise_high_share', 'noise_independent',
         'noise_diagonal', 'noise_uniform', 'noise_no_native', 'noise_common_clock',
         'noise_plain', 'noise_shuffled', 'noise_reliable', 'noise_reliable_half',
         'noise_local', 'noise_kinetic', 'noise_eb')


def technical_variance(counts, factors):
    """Moment estimates under a gamma-Poisson model of source technical triplicates."""
    counts = np.asarray(counts, dtype=float)
    factors = np.asarray(factors, dtype=float)
    if (counts.ndim != 3 or counts.shape[2]!=3 or counts.shape[1:]!=factors.shape
            or not np.isfinite(counts).all() or not np.isfinite(factors).all()
            or np.any(factors<=0) or np.any(counts<0) or np.any(counts!=np.floor(counts))):
        raise ValueError('Expected raw counts by gene, source time and technical triplicate')
    scaled = counts/factors
    means = scaled.mean(axis=2)
    positive = np.maximum(.5,means)
    poisson = (1./factors).mean(axis=1)/positive
    excess = np.clip(scaled.var(axis=2,ddof=1)/positive**2-poisson,0.,1.)
    usable = means>=10.
    pooled = max(.0025,float(np.median(excess[usable]))) if usable.any() else .0025
    shrunk = (4*pooled+(excess*usable).sum(axis=1))/(4+usable.sum(axis=1))
    return (poisson+shrunk[:,None])/(3*np.log(2.)**2)


def _mad(values):
    return np.median(np.abs(values-np.median(values)))/.67449


def assay_noise(times, values, technical=None):
    """Clock-specific error plus one shared reference in each source assay."""
    n,m = values.shape
    if technical is None:
        technical = np.zeros((n,m+1))
    if (technical.shape!=(n,m+1) or not np.isfinite(technical).all() or np.any(technical<0)):
        raise ValueError('Expected nonnegative variances for baseline then each observed clock')
    estimates = []
    for j in range(1,m-1):
        block = values[:,j-1:j+2]
        keep = np.isfinite(block).all(axis=1)
        if keep.sum()<4:
            continue
        fraction = (times[j]-times[j-1])/(times[j+1]-times[j-1])
        contrast = np.array([fraction-1.,1.,-fraction])
        # Coefficients sum to zero, so the baseline variance cancels.
        residual = _mad(block[keep]@contrast)**2
        expected = np.median(technical[keep,j:j+3]@(contrast**2))
        estimates.append((residual-expected)/(contrast@contrast))
    extra = max(.035**2,float(np.median(estimates))) if estimates else .035**2
    common = technical[:,0]+.5*extra
    return common[:,None,None]+np.eye(m)[None]*(technical[:,None,1:]+extra)


def _kernel(times,half,native):
    clock = np.log1p(times/20.)
    z = np.sqrt(3.)*np.abs(np.subtract.outer(clock,clock))/.8
    correlation = (1.+z)*np.exp(-z)
    rise = -np.expm1(-np.log(2.)*times[None]/half[:,None])
    amplitude = np.sqrt(rise/rise.max(axis=1,keepdims=True))
    reference = native/np.maximum(.03,np.abs(native).max(axis=1,keepdims=True))
    return (amplitude[:,:,None]*amplitude[:,None,:]*correlation
            +.3*reference[:,:,None]*reference[:,None,:])


def component(y, kernel, noise, same, scale, share, future_variance):
    """Log likelihood and marginal posterior for a future independent experiment."""
    shared = kernel*(scale**2*share)
    covariance = noise + shared + kernel*(scale**2*(1.-share))*same
    sign, logdet = np.linalg.slogdet(covariance)
    if np.any(sign<=0):
        raise ArithmeticError('Nonpositive covariance')
    inverse = np.linalg.inv(covariance)
    solved = inverse@y[:,:,None]
    score = -.5*(logdet+(y*solved[:,:,0]).sum(axis=1))
    center = (shared@solved)[:,:,0]
    prior = np.diagonal(kernel,axis1=1,axis2=2)*scale**2
    posterior = prior-((shared@inverse)*shared).sum(axis=2)
    if np.min(posterior)<-1.e-8:
        raise ArithmeticError('Negative conditional variance')
    return score, center, np.maximum(posterior,0.)+future_variance


def responsibilities(scores):
    """Estimate population weights without using any destination information."""
    weights = np.full(scores.shape[1],1./scores.shape[1])
    for _ in range(80):
        membership = softmax(scores+np.log(weights),axis=1)
        weights = (membership.sum(axis=0)+1.)/(len(scores)+len(weights))
    return softmax(scores+np.log(weights),axis=1)


def mixture_median(weights,means,variances):
    """A positive-variance mixture has its median between the component means."""
    lower,upper = means.min(axis=2),means.max(axis=2)
    sd = np.sqrt(variances)
    for _ in range(40):
        midpoint = .5*(lower+upper)
        cdf = (weights[:,None,:]*ndtr((midpoint[:,:,None]-means)/sd)).sum(axis=2)
        lower,upper = np.where(cdf<.5,midpoint,lower),np.where(cdf<.5,upper,midpoint)
    return .5*(lower+upper)


def interpolate(values,times,query):
    """Collapse coincident supported clocks, anchor at zero and hold the last value."""
    result = np.zeros((len(values),len(query)))
    for i,series in enumerate(values):
        keep = np.isfinite(series)
        if not keep.any():
            continue
        clocks,positions = np.unique(times[keep],return_inverse=True)
        curve = np.bincount(positions,weights=series[keep])/np.bincount(positions)
        result[i] = np.interp(query,np.r_[0.,clocks],np.r_[0.,curve])
    return result


def _infer(y,kernel,error,assay,shares):
    present = np.isfinite(y)
    useful = present.any(axis=1)
    if not useful.any():
        return np.zeros_like(y),np.zeros_like(y)
    future = float(np.median(np.diagonal(error,axis1=1,axis2=2)[present]))
    components = [(0.,0.)]+[(s,r) for s in (.08,.25,.75,2.) for r in shares]
    scores = np.zeros((len(y),len(components)))
    means = np.zeros((*y.shape,len(components)))
    variances = np.full_like(means,future)
    # Factor small dense matrices only for the observed slots of each mask.
    for mask in np.unique(present[useful],axis=0):
        rows = (present==mask).all(axis=1)
        selected = np.ix_(rows,mask)
        square = np.ix_(rows,mask,mask)
        same = np.equal.outer(assay[mask],assay[mask])
        response,signal,noise = y[selected],kernel[square],error[square]
        for j,(scale,share) in enumerate(components):
            score,mu,var = component(response,signal,noise,same,scale,share,future)
            scores[rows,j] = score
            means[selected+(j,)] = mu
            variances[selected+(j,)] = var
    weights = responsibilities(scores[useful])
    median = np.full_like(y,np.nan)
    average = np.full_like(y,np.nan)
    median[useful] = mixture_median(weights,means[useful],variances[useful])
    average[useful] = (weights[:,None,:]*means[useful]).sum(axis=2)
    median[~present] = np.nan
    average[~present] = np.nan
    return median,average


def _reliable(y,error):
    observed = np.diagonal(error,axis1=1,axis2=2)
    adjusted = y.copy()
    for j,column in enumerate(y.T):
        keep = np.isfinite(column)
        if not keep.any():
            continue
        finite = column[keep]
        spread = np.minimum(finite**2,(3*_mad(finite))**2).mean()
        signal = max(.05**2,spread-np.median(observed[keep,j]))
        adjusted[:,j] *= signal/(signal+observed[:,j])
    local = y*np.maximum(y*y-observed,0.)/(y*y+observed)
    return adjusted,local


def forecasts(training,genes,minutes,half,native,technical=None):
    """Issue all models from source data in common gene order.

    Native has the clock columns of each input assay concatenated in training
    order. Only the single count-source case accepts technical variance.
    """
    half = np.asarray(half,dtype=float)
    minutes = np.asarray(minutes,dtype=float)
    n = len(genes)
    if (not n or len(set(genes))!=n or len(training) not in (1,2)
            or (len(training)!=1 and technical is not None) or half.shape!=(n,)
            or np.any(half<=0.) or not np.isfinite(half).all()
            or minutes.ndim!=1 or not minutes.size or np.any(minutes<0.) or not np.isfinite(minutes).all()):
        raise ValueError('Invalid aligned training evidence')
    blocks,clocks,groups,errors = [],[],[],[]
    reliable,local,kinetic = [],[],[]
    for i,(symbols,clock,values) in enumerate(training):
        t = np.asarray(clock,dtype=float)
        y = np.array(values,dtype=float,copy=True)
        if (not np.array_equal(symbols,genes) or t.ndim!=1 or len(t)<1 or not np.isfinite(t).all()
                or t[0]<=0. or np.any(np.diff(t)<=0.) or y.shape!=(n,len(t)) or np.isinf(y).any()):
            raise ValueError('Invalid source assay')
        for col in y.T:
            measured = col[np.isfinite(col)]
            if len(measured):
                col -= np.median(measured)
        covariance = assay_noise(t,y,technical)
        adjusted,adaptive = _reliable(y,covariance)
        kinetic.append((genes,t,adjusted))
        reliable.append(interpolate(adjusted,t,minutes))
        local.append(interpolate(adaptive,t,minutes))
        clocks.append(t)
        groups.extend([i]*len(t))
        blocks.append(y)
        errors.append(covariance)

    times = np.concatenate(clocks)
    assay = np.array(groups)
    observed = np.concatenate(blocks,axis=1)
    native = np.asarray(native,dtype=float)
    if native.shape!=observed.shape or not np.isfinite(native).all():
        raise ValueError('Source simulation must match every positive clock')
    error = np.zeros((n,len(times),len(times)))
    for i,block in enumerate(errors):
        error[np.ix_(np.arange(n),assay==i,assay==i)] = block
    pooled = np.mean(reliable,axis=0)
    bank = dict(noise_reliable=pooled,noise_reliable_half=pooled*.5,noise_local=np.mean(local,axis=0),
                noise_kinetic=systems_mixture.predict(dict(zip(genes,half)),kinetic,genes,minutes))
    shares = (.5,) if len(training)==1 else (0.,.5,.95)
    kernel = _kernel(times,half,native)
    permutation = np.random.default_rng(604).permutation(n)
    diagonal = np.eye(len(times))
    remaining = np.diagonal(error,axis1=1,axis2=2)[np.isfinite(observed)]
    level = float(np.median(remaining)) if len(remaining) else .035**2
    for branch in NAMES[1:10]:
        K,R,ratios = kernel,error,shares
        if branch in ('noise_low_share','noise_high_share'):
            ratios = (.25,) if branch=='noise_low_share' else (1.,)
        elif branch=='noise_independent':
            K = np.broadcast_to(np.equal.outer(times,times),kernel.shape)
        elif branch=='noise_diagonal':
            R = error*diagonal
        elif branch=='noise_uniform':
            R = np.broadcast_to(level*diagonal,error.shape)
        elif branch=='noise_shuffled':
            K = kernel[permutation]
        elif branch in ('noise_no_native','noise_plain','noise_common_clock'):
            clocks_used = half if branch=='noise_no_native' else np.full(n,240.)
            shape = native if branch=='noise_common_clock' else np.zeros_like(native)
            K = _kernel(times,clocks_used,shape)
        median,_ = _infer(observed,K,R,assay,ratios)
        bank[branch] = interpolate(median,times,minutes)
    midpoint,average = _infer(observed,kernel,error,assay,shares)
    bank['noise_mean'] = interpolate(average,times,minutes)
    bank['noise_eb'] = interpolate(midpoint,times,minutes)
    return {k:bank[k] for k in NAMES}
