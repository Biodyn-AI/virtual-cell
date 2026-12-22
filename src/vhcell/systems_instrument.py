"""Nonlinear instrument calibration and finite positive RNA response trajectories."""
import numpy as np
from scipy.optimize import least_squares

from . import systems_mixture, systems_noise
from .systems_observer import calibrate

NAMES = ('instrument_linear','instrument_kinetic','instrument_identity','instrument_local',
         'instrument_tangent','instrument_pooled','instrument_shuffled','instrument_naive',
         'instrument_single','instrument_log','instrument_common','instrument_gaussian',
         'instrument_no_counts','instrument_mean','instrument')
AMPLITUDES = np.array([-4,-2,-1,-.4,-.15,.15,.4,1,2,4,6])
INTERVALS = ((0,30),(0,90),(0,np.inf),(30,np.inf),(90,np.inf))


def intensity(z, background, saturation):
    concentration = np.exp2(z)
    return np.log2(background + concentration/(1.+saturation*concentration))


def derivative(z, background, saturation):
    concentration = np.exp2(z)
    denominator = 1.+saturation*concentration
    return concentration/(denominator*(background*denominator+concentration))


def fit_sensor(z, x, y, u, v):
    """First-order errors in both standards, with a robust preparation error floor."""
    def residual(log_parameters):
        b,q = np.exp(log_parameters)
        upper,lower = z+.5*x,z-.5*x
        predicted = intensity(upper,b,q)-intensity(lower,b,q)
        slope = .5*(derivative(upper,b,q)+derivative(lower,b,q))
        return (y-predicted)/np.sqrt(.25**2+v+u*slope**2)

    fit = least_squares(residual, np.log([.1,.1]), loss='soft_l1',
                        bounds=(np.log(1e-4),np.log(10.)), max_nfev=200)
    if not fit.success:
        raise ArithmeticError('Calibration did not converge')
    parameters = np.exp(fit.x)
    return parameters, dict(background=float(parameters[0]),saturation=float(parameters[1]),
                            rank=int(np.linalg.matrix_rank(fit.jac)),bounds=fit.active_mask.tolist(),
                            evaluations=int(fit.nfev),cost=float(fit.cost))


def sensor(sequence, array, genes):
    """Align the independent reference specimens before looking up modeled symbols."""
    for sample in sequence,array:
        if len(set(sample['hgnc_id']))!=len(sample['genes']):
            raise ValueError('Ambiguous reference identity')
    _,i,j = np.intersect1d(sequence['hgnc_id'],array['hgnc_id'],return_indices=True)
    symbols = sequence['genes'][i]
    if not np.array_equal(symbols,array['genes'][j]):
        raise ValueError('Discordant reference identities')
    x,y = sequence['log2fc'][i],array['log2fc'][j]
    u,v = sequence['technical_var'][i],array['technical_var'][j]
    first,second = sequence['log2_mean'][i].mean(1),array['log2_mean'][j].mean(1)
    keep = (sequence['stable_support'][i] & array['stable_support'][j] & (u>=0) & (v>=0)
            & np.isfinite(np.stack([x,y,u,v,first,second])).all(axis=0))
    if keep.sum()<100:
        raise ValueError('Too few eligible reference pairs')

    def center(values):
        return values[keep]-np.median(values[keep])

    z = np.clip(.5*(center(first)+center(second)),-4.,4.)
    parameters,report = fit_sensor(z,center(x),center(y),u[keep],v[keep])
    ordinary,check = fit_sensor(z,center(x),center(y),0.,0.)
    position = np.zeros(len(genes))
    _,rows,pairs = np.intersect1d(genes,symbols[keep],return_indices=True)
    position[rows] = z[pairs]
    permutation = np.random.default_rng(1616).permutation(len(genes))
    previous,summary = calibrate(sequence,array,genes)
    mapping = dict(z=position,shuffled=position[permutation],parameters=parameters,
                   ordinary=ordinary,local=previous['local'])
    return mapping, dict(training=int(keep.sum()),aligned=len(rows),errors=report,
                         ordinary=check,linear=summary)


def transform(d, instrument, mode='instrument', rows=slice(None)):
    """Predicted log2 change on a measurement platform. Sequencing defines the unit."""
    if instrument is None or mode=='instrument_identity':
        return d
    match = (len(d),) + (1,)*(d.ndim-1)
    if mode=='instrument_local':
        return d*instrument['local'][rows].reshape(match)
    key = 'shuffled' if mode=='instrument_shuffled' else 'z'
    z = instrument[key][rows].reshape(match)
    if mode=='instrument_pooled':
        z = np.zeros_like(z)
    b,q = instrument['ordinary' if mode=='instrument_naive' else 'parameters']
    if mode=='instrument_tangent':
        return d*derivative(z,b,q)
    return intensity(z+d,b,q)-intensity(z,b,q)


def profiles(half, times, mode='instrument'):
    """One null plus grouped products of decay, pulse, lag mixture and synthesis level."""
    terms = [np.zeros((len(half),1,len(times)))]
    ordinary = np.full_like(half,240.,dtype=float) if mode=='instrument_common' else half
    abundance = np.exp2(AMPLITUDES)-1.
    for lifetime in (ordinary,np.full(len(half),15.)):
        rate = np.log(2.)/lifetime[:,None]
        for left,right in INTERVALS:
            def induced(delay):
                t = times-delay
                active = np.maximum(0.,np.minimum(t,right)-left)
                tail = np.maximum(0.,t-right)
                return -np.expm1(-rate*active)*np.exp(-rate*tail)

            immediate = induced(0.)
            log = np.log2(1.+immediate[:,None,:]*abundance[:,None])
            terms.append(log)
            if mode!='instrument_single':
                delayed = induced(60.)
                if mode=='instrument_log':
                    mixed = .5*(log + np.log2(1.+delayed[:,None,:]*abundance[:,None]))
                else:
                    mixed = np.log2(1.+.5*(immediate+delayed)[:,None,:]*abundance[:,None])
                terms.append(mixed)
    return np.concatenate(terms,axis=1)


def likelihood(curves, observed, covariance, gaussian=False):
    """Marginalize missing times by restricting each assay covariance before inversion."""
    finite = np.isfinite(observed)
    delta = np.where(finite[:,None,:],curves-observed[:,None,:],0.)
    mask = finite[:,:,None] & finite[:,None,:]
    restricted = np.where(mask,covariance,0.)+np.eye(observed.shape[1])*(~finite)[:,None,:]
    distance = np.sum((delta @ np.linalg.inv(restricted))*delta,axis=2)
    if gaussian:
        return -.5*distance
    return -.5*(5.+finite.sum(axis=1,keepdims=True))*np.log1p(distance/5.)


def groups(n):
    split = np.empty(n,dtype=int)
    split[np.random.default_rng(616).permutation(n)] = np.arange(n)%2
    return split


def frequencies(scores):
    """Contract posterior sums without storing a separate matrix per EM iteration."""
    count,m = scores.shape
    if not count:
        return np.full(m,1./m)
    likelihoods = np.exp(scores-scores.max(axis=1,keepdims=True))
    weights = np.full(m,1./m)
    for _ in range(40):
        effective = weights * (likelihoods.T @ (1./(likelihoods @ weights)))
        weights = (effective+1.)/(count+m)
    return weights


def membership(scores, available):
    split = groups(len(scores))
    probabilities = np.empty_like(scores)
    for group in range(2):
        test = split==group
        weights = frequencies(scores[(~test) & available])
        rows = scores[test]
        density = weights*np.exp(rows-rows.max(axis=1,keepdims=True))
        probabilities[test] = density/density.sum(axis=1,keepdims=True)
    return probabilities


def median(curves, probabilities):
    order = np.argsort(curves,axis=1,kind='stable')
    cumulative = np.cumsum(np.take_along_axis(probabilities[:,:,None],order,axis=1),axis=1)
    selected = np.argmax(cumulative>=.5,axis=1,keepdims=True)
    index = np.take_along_axis(order,selected,axis=1)
    return np.take_along_axis(curves,index,axis=1)[:,0]


def _posterior(assays, half, mode, times, support):
    # Limit temporary matrices to 128 genes and recreate the template block for summaries.
    batches = [slice(k,k+128) for k in range(0,len(half),128)]
    scores = []
    for rows in batches:
        curves = profiles(half[rows],times,mode)
        score = np.zeros(curves.shape[:2])
        start = 0
        for obs,noise,uncounted,mapping in assays:
            end = start+obs.shape[1]
            prediction = transform(curves[:,:,start:end],mapping,mode,rows)
            error = uncounted if mode=='instrument_no_counts' else noise
            score += likelihood(prediction,obs[rows],error[rows],mode=='instrument_gaussian')
            start = end
        scores.append(score)
    probabilities = membership(np.vstack(scores),support.any(axis=1))
    mean,typical = np.empty(support.shape),np.empty(support.shape)
    for rows in batches:
        curves = profiles(half[rows],times,mode)
        typical[rows] = median(curves,probabilities[rows])
        mean[rows] = np.einsum('nj,njt->nt',probabilities[rows],curves)
    return np.where(support,typical,np.nan),np.where(support,mean,np.nan)


def forecasts(training, queries, genes, half, maps, technical=None):
    """Only supplied source outcomes enter the likelihood or learn population weights."""
    if (set(training) & set(queries) or not training or not queries or half.shape!=(len(genes),)
            or len(set(genes))!=len(genes) or set(training)|set(queries)!=set(maps)):
        raise ValueError('Invalid transfer roles')
    if technical is not None and (len(training)!=1 or any(maps[s] is not None for s in training)):
        raise ValueError('Technical counts only admissible for sequencing as source')
    half = np.where(np.isfinite(half)&(half>0),half,240.)
    query = np.unique(np.concatenate(list(queries.values())))
    if not len(query) or not np.isfinite(query).all() or query.min()<0:
        raise ValueError('Invalid receiving clocks')
    assays,adjusted = [],[]
    for name,(symbols,t,y) in training.items():
        if (not np.array_equal(symbols,genes) or y.shape!=(len(genes),len(t)) or not len(t)
                or np.isinf(y).any() or t.min()<=0 or (np.diff(t)<=0).any() or not np.isfinite(t).all()):
            raise ValueError('Invalid source')
        center = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.
                           for col in y.T])
        observed = y-center
        noise = systems_noise.assay_noise(t,observed,technical)
        uncounted = systems_noise.assay_noise(t,observed) if technical is not None else noise
        assays.append((observed,noise,uncounted,maps[name]))
        gain = transform(np.ones((len(genes),1)),maps[name],'instrument_tangent')
        adjusted.append((symbols,t,observed/np.maximum(gain,.1)))
    reference = np.mean([systems_noise.interpolate(y,t,query) for _,t,y in adjusted],axis=0)
    kinetic = systems_mixture.predict(dict(zip(genes,half)),adjusted,genes,query,use_null=True)
    support = np.column_stack([np.isfinite(obs) for obs,_,_,_ in assays])
    times = np.concatenate([t for _,t,_ in adjusted])
    typical,mean = _posterior(assays,half,'instrument',times,support)
    sequencing = all(maps[k] is None for k in training)
    out = {k:{} for k in queries}
    for mode in NAMES:
        # A destination-only observation change does not require relearning the source prior.
        reuse = ((sequencing and mode in NAMES[2:8]) or mode=='instrument'
                 or (mode=='instrument_no_counts' and technical is None))
        if mode in NAMES[:2]:
            latent = reference if mode==NAMES[0] else kinetic
        elif reuse or mode=='instrument_mean':
            latent = mean if mode=='instrument_mean' else typical
        else:
            latent,_ = _posterior(assays,half,mode,times,support)
        for key,t in queries.items():
            measured = transform(latent,maps[key],mode)
            if mode in NAMES[:2]:
                out[key][mode] = measured[:,np.searchsorted(query,t)]
            else:
                out[key][mode] = systems_noise.interpolate(measured,times,t)
    return out
