"""Visible-count mixture and reference error transfer for study 413."""
import numpy as np
from scipy.special import gammaln, logsumexp

METHODS = ('capture_poisson', 'capture_untruncated', 'capture_states',
           'capture_log', 'capture_shuffled', 'capture_pooled', 'capture')


def posterior(x, rates, mix, fixed=False):
    """Integrate the cell multiplier analytically. Selection cancels given x."""
    logp = x @ np.log(rates).T - gammaln(x+1).sum(1,keepdims=True)
    total = rates.sum(1)
    if fixed:
        logp -= total
        mean = np.ones_like(logp)
    else:
        shape = 4+x.sum(1,keepdims=True)
        mean = shape/(4+total)
        logp += gammaln(shape)-gammaln(4)+4*np.log(4)-shape*np.log(4+total)
    logp += np.log(mix)
    marginal = logsumexp(logp,axis=1)
    return np.exp(logp-marginal[:,None]), mean, marginal


def zero_mass(rates, fixed):
    total = rates.sum(1)
    return np.exp(-total) if fixed else (4/(4+total))**4


def augment_zeros(sizes, rates, mix, fixed=False):
    """Expected rejected rows before obtaining each person's observed sample."""
    empty = mix*zero_mass(rates,fixed)
    return sizes[:,None]*empty/(1-empty.sum(1,keepdims=True))


def initial_rates(x, components):
    # Unique rows are lexicographically sorted. Multiplicities preserve cell weights.
    rows, counts = np.unique(x,axis=0,return_counts=True)
    z = np.log1p(rows)
    centered = z-np.average(z,axis=0,weights=counts)
    z = centered/np.maximum(.15,np.sqrt(np.average(centered**2,axis=0,weights=counts)))
    index = np.argmin((z*z).sum(1))
    nearest = np.full(len(z),np.inf)
    group = np.zeros(len(z),dtype=int)
    rates = np.empty((components,x.shape[1]))
    for k in range(components):
        rates[k] = rows[index]
        distance = ((z-z[index])**2).sum(1)
        group[distance<nearest] = k
        nearest = np.minimum(nearest,distance)
        index = np.argmax(nearest)
    for k in np.unique(group):
        rates[k] = np.average(rows[group==k],axis=0,weights=counts[group==k])
    return np.maximum(rates,.01)


def features(x, rates, mix, fixed=False):
    p, multiplier, _ = posterior(x,rates,mix,fixed)
    expected = multiplier[:,:,None]*rates
    residual = (x[:,None]-expected)/np.sqrt(1+expected)
    return np.hstack((p,p*(multiplier-1),(p[:,:,None]*residual).reshape(len(x),-1)))


def fit(panels, steps=40, components=12, poisson=False, augment=True):
    sizes = np.array([len(panel) for panel in panels])
    x = np.vstack(panels).astype(float)
    if (x.ndim!=2 or x.shape[1]!=5 or not np.isfinite(x).all() or np.any(sizes==0)
            or np.any(x<0) or np.any(x!=np.floor(x)) or np.any(x.sum(1)==0)):
        raise ValueError('Require nonempty panels of five counts with positive row totals')
    offset = np.r_[0,sizes.cumsum()[:-1]]
    person = np.repeat(np.arange(len(sizes)),sizes)
    rates = initial_rates(x,components)
    mix = np.full((len(sizes),components),1/components)
    for _ in range(steps):
        p, multiplier, _ = posterior(x,rates,mix[person],poisson)
        mass = np.add.reduceat(p,offset,axis=0)
        exposure = (p*multiplier).sum(0)
        if augment:
            missing = augment_zeros(sizes,rates,mix,poisson)
            mass += missing
            exposure += missing.sum(0)*(1. if poisson else 4/(4+rates.sum(1)))
        rates = (p.T@x+.01)/(exposure[:,None]+.01)
        mix = (mass+1)/(mass.sum(1,keepdims=True)+components)
    p, _, logp = posterior(x,rates,mix[person],poisson)
    zero = mix@zero_mass(rates,poisson)
    implied = np.sum(sizes/(1-zero))
    info = dict(log_likelihood=float(logp.sum()-sizes@np.log1p(-zero)),
                mass=p.mean(0).tolist(),missing_fraction=float(1-len(x)/implied),
                rates=rates.tolist(), proportions=mix.tolist())
    return np.split(features(x,rates,mix[person],poisson),offset[1:]), info


def corrections(z, target):
    """Use only the four observed blocks for scaling and ridge estimation."""
    n = len(z)
    dim = z[0].shape[1]
    ref = np.stack([panel[:128] for panel in z]).reshape(n,4,32,dim)
    ref -= ref.mean(2,keepdims=True)
    scale = np.maximum(.1,np.sqrt((ref**2).mean((0,1,2))))
    ref = np.clip(ref/scale,-5,5)
    ref -= ref.mean(2,keepdims=True)

    def coefficients(x,y,penalty):
        x = x.reshape(-1,dim)
        return np.linalg.solve(x.T@x+(len(x)*penalty)*np.eye(dim),x.T@y.reshape(-1,6))

    pooled = coefficients(ref,target,.1)
    for panel,r,y in zip(z,ref,target,strict=True):
        query = panel[128:]
        query = np.clip((query-query.mean(0))/scale,-5,5)
        query -= query.mean(0)
        yield np.stack((query@pooled,query@coefficients(r,y,1.)),axis=2)


def directions(panels, masked_predictions, targets):
    if masked_predictions.shape!=(len(panels),14,128,6) or targets.shape!=(len(panels),128,6):
        raise ValueError('Expected 14 disjoint-block predictions on 128 references per person')
    errors = targets-masked_predictions.mean(1)
    rng = np.random.default_rng(413)
    shuffled = np.array([[rng.permutation(block) for block in person]
                         for person in errors.reshape(-1,4,32,6)]).reshape(errors.shape)
    diagnostics = {}
    full,diagnostics['full'] = fit(panels)
    fixed,diagnostics['poisson'] = fit(panels,poisson=True)
    untruncated,diagnostics['untruncated'] = fit(panels,augment=False)
    groups = [full,fixed,untruncated,[x[:,:12] for x in full],[np.log1p(x) for x in panels]]
    banks = [corrections(z,errors) for z in groups]+[corrections(full,shuffled)]
    return (np.concatenate(piece,axis=2) for piece in zip(*banks,strict=True)), diagnostics


def fits(grams, exclude=None):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown laboratory')
    g = np.mean([m for k,m in grams.items() if k!=exclude],axis=0)
    if g.shape!=(102,102) or not np.isfinite(g).all():
        raise ValueError('Require 101 columns and one target')
    penalty = np.full(101,.0001)
    penalty[np.r_[:54,68:81]] = .00001
    weights = {}
    for key,extra in zip(METHODS,([91,92],[93,94],[95,96],[97,98],[99,100],[89],[89,90]),strict=True):
        ids = np.r_[:89,extra]
        w = np.zeros(101)
        w[ids] = np.linalg.solve(g[np.ix_(ids,ids)]+np.diag(penalty[ids]),g[ids,-1])
        weights[key] = w
    return weights
