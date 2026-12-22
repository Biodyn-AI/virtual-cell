"""One-day protein changes conditional on an RNA endpoint in a separate preparation."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import exprel, roots_legendre


@dataclass(frozen=True)
class Clocks:
    delay: np.ndarray
    rna: np.ndarray
    protein: np.ndarray
    demand: np.ndarray


LENGTHS = (1440., 720., 360.)
SCALES = (.5, 1., 2.)


def bridge(c, elapsed, length):
    """Two low-pass filters after onset. Take the equal-rate limit at near ties."""
    a, b = 1 / c.delay, np.log(2) / c.rna
    close = np.abs(a-b) < 1e-6 * (a+b)

    def rise(t):
        values = (a * -np.expm1(-b*t) - b * -np.expm1(-a*t)) / np.where(close, 1., a-b)
        u = .5 * (a+b) * t
        return np.where(close, 1 - (1+u)*np.exp(-u), values)

    return rise(np.asarray(elapsed)[:, None]) / rise(length)


def conditional(z, c, order=192, *, controls=True):
    """Integrate protein renewal over a finite prior on histories and turnover."""
    fields = (c.delay, c.rna, c.protein, c.demand)
    if (z.ndim != 1 or not z.size or not np.isfinite(z).all() or
            any(v.shape != z.shape or not np.isfinite(v).all() for v in fields) or
            any(np.any(v <= 0) for v in fields[:3]) or np.min(c.demand) < 0 or c.demand.sum() <= 0):
        raise ValueError('Require finite aligned inputs, positive clocks and a demand panel')
    mass = c.demand / c.demand.sum()
    nodes, weights = roots_legendre(order)
    pools = ('translation', 'no_pool', 'fixed_pool') if controls else ('translation',)
    estimates = {name:np.empty((3, 2, 3, len(z))) for name in pools}
    for i, length in enumerate(LENGTHS):
        t = length * (1+nodes) / 2
        m = np.exp2(bridge(c, t, length) * z)
        for j, production in enumerate((m, 2*m/(1+m))):
            demand = (production @ mass)[:, None]
            for k, scale in enumerate(SCALES):
                rate = np.log(2) / (scale*c.protein)
                kernel = np.exp((t-length)[:, None] * rate) * rate
                kernel *= (weights * (length/2))[:, None]
                for name, allocation in zip(pools, (np.sqrt(demand), 1., demand)):
                    change = np.sum(kernel * (production/allocation - 1), axis=0)
                    estimates[name][i,j,k] = np.log1p(change) / np.log(2)
    # Replicating central half-times twice gives the registered discrete median.
    def repeated(matrix):
        return np.repeat(matrix, [1,2,1], axis=2)

    output = {key:repeated(v).mean((0,1,2)) for key,v in estimates.items()}
    if controls:
        main = repeated(estimates['translation'])
        output.update(zip(('early','mid','late'), main.mean((1,2))))
        output.update(zip(('linear','occupied'), main.mean((0,2))))
        output['single'] = estimates['translation'][:,:,1].mean((0,1))
        output['median'] = np.median(main, axis=(0,1,2))
    if not all(np.isfinite(v).all() for v in output.values()):
        raise ArithmeticError('Invalid integrated protein value')
    return output


def adaptive(z, c):
    """Verify the nominee by adaptive quadrature of absolute production plus surviving stock."""
    low = np.minimum(1/c.delay, np.log(2)/c.rna)
    gap = abs(1/c.delay - np.log(2)/c.rna)
    rates = np.log(2)/(np.asarray(SCALES)[:,None]*c.protein)

    def rise(t):
        return 1 - np.exp(-low*t)*(1 + low*t*exprel(-gap*t))

    curves = []
    for length in LENGTHS:
        endpoint = rise(length)

        def production(t):
            r = np.exp2(z * rise(t)/endpoint)
            u = np.stack((r, 2/(1+1/r)))
            d = np.average(u, axis=1, weights=c.demand)
            return (u/np.sqrt(d[:,None]))[:,None] * rates * np.exp(-(length-t)*rates)

        mass, error = quad_vec(production, 0., length, epsrel=1e-11, epsabs=1e-11, norm='max')
        if not np.isfinite(error) or error > 1e-9:
            raise ArithmeticError('Adaptive integral did not converge')
        logfold = np.log2(mass + np.exp(-rates*length))
        curves.append(np.average(logfold, axis=1, weights=(1,2,1)))
    return np.mean(curves, axis=(0,1))


def simple_controls(z, c):
    values = {'zero':np.zeros_like(z)}
    for scale in (5,10,20,30,40,50,75,100,125,150,200,250,350,500,750,1000):
        values[f'rna_{scale:04d}'] = (scale/1000)*z
    for scale in (50,100,200):
        values[f'clip_{scale:04d}'] = (scale/1000)*np.clip(z, -1., 1.)
    h = np.log(2)*1440 / c.protein
    fraction = -np.expm1(-h)
    m = np.exp2(z)
    values['step'] = np.log2(1 + fraction*(m-1))
    for half in (360,1440,2880,5760):
        values[f'step_{half}'] = np.log2(1 + (1-2**(-1440/half))*(m-1))
    values['step_occupied'] = np.log2(1 + fraction*(m-1)/(m+1))
    values['step_log'] = fraction*z
    values['ramp_log'] = (1-fraction/h)*z
    return values


def scrambled(c, masks=None):
    """Preserve clock triples jointly and optionally their evidence strata."""
    rng = np.random.default_rng(614)
    if masks is None:
        idx = rng.permutation(len(c.rna))
    else:
        code = sum(multiplier*masks[key] for multiplier,key in
                   [(8,'modeled'),(4,'span_known'),(2,'rna_measured'),(1,'protein_measured')])
        idx = np.arange(len(code))
        for value in np.unique(code):
            rows = np.flatnonzero(code==value)
            idx[rows] = rng.permutation(rows)
    return Clocks(c.delay[idx], c.rna[idx], c.protein[idx], c.demand)


def alternatives(rna, c, masks, order=192):
    """Emit every conditional and simple forecast in design order, including fallback rows."""
    seen = np.isfinite(rna)
    if rna.ndim!=1 or np.isinf(rna).any() or not seen.any():
        raise ValueError('Invalid measured RNA vector')
    for key in ('modeled','span_known','rna_measured','protein_measured'):
        if masks[key].shape != rna.shape or masks[key].dtype != np.bool_:
            raise ValueError('Invalid evidence mask')
    z = np.where(seen, rna, 0.)
    values = simple_controls(z, c)
    extra = conditional(z, c, order)
    main = extra.pop('translation')
    extra.update(half=.5*main, quarter=.25*main, centered=main-np.median(main[seen]))
    modeled = masks['modeled']
    neutral = Clocks(np.full_like(z,10.), np.full_like(z,240.), np.full_like(z,1440.), c.demand)
    within = Clocks(np.where(modeled,c.delay,10.), np.where(modeled,c.rna,240.),
                    np.where(modeled,c.protein,1440.), c.demand)
    variants = dict(
        uniform_rna=replace(neutral, protein=c.protein),
        uniform_protein=replace(c, protein=neutral.protein),
        uniform=neutral,
        shrunk=Clocks(np.sqrt(10*c.delay), np.sqrt(240*c.rna), np.sqrt(1440*c.protein), c.demand),
        within=replace(within, demand=np.where(modeled,c.demand,0.)),
        within_clocks=within,
        shuffle=scrambled(c),
        shuffle_known=scrambled(c,masks),
        demand_shuffle=replace(c, demand=np.random.default_rng(614).permutation(c.demand)))
    for key, clocks in variants.items():
        extra[key] = conditional(z, clocks, order, controls=False)['translation']
    centered = np.where(seen, z-np.median(z[seen]), 0.)
    extra['centered_rna'] = conditional(centered,c,order,controls=False)['translation']
    values.update({'translation_'+key:v for key,v in extra.items()})
    values['translation'] = main
    return {key:np.where(seen,v,0.) for key,v in values.items()}
