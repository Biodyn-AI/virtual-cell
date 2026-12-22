"""Cell-line abundance priors and signed transcriptional competition for study 606."""
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
from scipy.stats import rankdata

from .systems_adaptation import Network

MODES = ('full', 'neutral', 'anonymous', 'shuffle_context', 'shuffle_matched', 'routing_only',
         'promoter_only', 'parental_only', 'protein_only', 'linear_context', 'nonadaptive',
         'no_erk', 'no_akt', 'zero', 'half_step')
LN2 = np.log(2.)


def translate_table(rows, catalog, protein):
    """Match one exact row per gene and rank positive values within the entire source."""
    symbols = Counter(g for _, g, _ in rows)
    ids = Counter(key for key, _, _ in rows)
    values = {}
    for key, gene, raw in rows:
        if gene not in catalog or symbols[gene] != 1:
            continue
        ensembl, uniprot = catalog[gene]
        if protein:
            if key.partition('-')[0] not in uniprot:
                continue
        elif ids[key] != 1 or key != ensembl or not key:
            continue
        value = float(raw)
        if protein and (not np.isfinite(value) or value <= 0):
            continue
        if not np.isfinite(value) or value < 0:
            raise ValueError('Invalid deposited RPKM')
        values[gene] = value
    positive = [g for g,v in values.items() if v > 0]
    if not positive:
        raise ValueError('No unambiguous positive measurements')
    ranks = rankdata([values[g] for g in positive], method='average')
    values.update(zip(positive, (ranks-.5)*2/len(positive), strict=True))
    return values


def abundance(channels, mode):
    """Average measured scores. A missing channel has no vote. No votes gives one."""
    if channels.ndim != 2 or channels.shape[1] != 3 or np.any((channels < 0) | (channels > 2)):
        raise ValueError('Require RNA, footprint and protein ranks in [0,2] or NaN')
    if mode in ('neutral', 'anonymous'):
        return np.ones(len(channels))
    if mode == 'parental_only':
        channels = channels[:, :2]
    if mode == 'protein_only':
        channels = channels[:, 2:]
    votes = np.isfinite(channels).sum(axis=1)
    return np.divide(np.nansum(channels, axis=1), votes, out=np.ones(len(votes)), where=votes > 0)


def _mass(matrix):
    return np.asarray(abs(matrix).sum(axis=1)).ravel()


def reweight(matrix, scale):
    adjusted = matrix.multiply(scale[None,:]).tocsr()
    adjusted.eliminate_zeros()
    previous, current = _mass(matrix), _mass(adjusted)
    excess = current > previous
    factor = np.ones(len(current))
    factor[excess] = previous[excess]/current[excess]
    return adjusted.multiply(factor[:,None]).tocsr()


def contextualize(net: Network, channels, mode):
    """Reallocate only within each original direct, recurrent or transcriptional budget."""
    if mode not in MODES or len(channels) != len(net.nodes):
        raise ValueError('Unknown mode or misaligned context')
    rng = np.random.default_rng(606)
    weights = abundance(channels, mode)
    fixed = np.isin(np.arange(len(weights)), net.clamps)
    if mode == 'shuffle_context':
        weights = rng.permutation(weights)
    if mode == 'shuffle_matched':
        groups = defaultdict(list)
        regulators = net.transcription.getnnz(axis=0) > 0
        for i, key in enumerate(zip(fixed, regulators, np.isfinite(channels).sum(1), strict=True)):
            groups[key].append(i)
        for key in sorted(groups):
            group = groups[key]
            weights[group] = rng.permutation(weights[group])
    signal, tf = net.signal, net.transcription
    if mode == 'anonymous':
        order = np.arange(len(weights))
        order[~fixed] = rng.permutation(order[~fixed])
        signal, tf = signal[order], tf[rng.permutation(len(net.genes))]
        net = replace(net, delay=np.full_like(net.delay, 10.),
                      rna_half=np.full_like(net.rna_half, 240.),
                      protein_half=np.full_like(net.protein_half, 1440.))
    if mode != 'promoter_only':
        direct = reweight(signal.multiply(fixed[None,:]), weights)
        recurrent = reweight(signal.multiply(~fixed[None,:]), weights)
        signal = direct + recurrent
    if mode != 'routing_only':
        tf = reweight(tf, weights)
    limits = [float(_mass(layer).max()) for layer in (signal[:,~fixed], signal, tf)]
    if not all(v <= cap + 1.e-12 for v,cap in zip(limits, (.65,1.,1.), strict=True)):
        raise ArithmeticError('Row budget exceeded')
    return replace(net, signal=signal, transcription=tf, max_recurrent=limits[0],
                   max_signal=limits[1], max_transcription=limits[2])


def competing_response(matrix):
    """Compile the two signed sums once. log1p/expm1 resolve inputs close to rest."""
    plus, minus = matrix.maximum(0.), (-matrix).maximum(0.)
    plus.eliminate_zeros()
    minus.eliminate_zeros()

    def evaluate(z):
        up, down = np.expm1(LN2*z), np.expm1(-LN2*z)
        forward = plus @ up + minus @ down
        reverse = plus @ down + minus @ up
        return (.5/LN2)*(np.log1p(forward)-np.log1p(reverse))
    return evaluate


def simulate(net: Network, minutes, driver, mode='full'):
    """Advance the contextualized network by the 601 Heun scheme in log2 stocks."""
    times = np.asarray(minutes, dtype=float)
    driver = np.asarray(driver, dtype=float)
    if (mode not in MODES or times.ndim != 1 or len(times) < 2 or times[0] != 0.
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0.)
            or driver.ndim != 2 or driver.shape[1] != 3 or len(driver) < 2
            or driver[0,0] != 0. or driver[-1,0] < times[-1] or not np.isfinite(driver).all()
            or np.any(np.diff(driver[:,0]) <= 0.)):
        raise ValueError('Invalid clocks or mode')
    signal = driver[:,1:]*.5
    if mode in ('no_erk','zero'):
        signal[:,0] = 0.
    if mode in ('no_akt','zero'):
        signal[:,1] = 0.
    rates = [1./net.delay, LN2/net.rna_half, LN2/net.protein_half]
    if any(not np.isfinite(rate).all() or rate.min() <= 0. for rate in rates):
        raise ValueError('Invalid kinetic clocks')
    fastest = max(.25, *(r.max() for r in rates))
    step = min(.5 if mode == 'half_step' else 1., 1./fastest)
    if step <= np.spacing(times[-1]):
        raise ValueError('Unresolvable step')
    initiation = (net.transcription.__matmul__ if mode == 'linear_context'
                  else competing_response(net.transcription))

    def clamp(t):
        return np.repeat([np.interp(t, driver[:,0], trace) for trace in signal.T], 2)

    def derivative(state):
        activity, slow, precursor, rna, protein = state
        z = activity if mode == 'nonadaptive' else activity-slow
        return ((net.signal @ activity - activity)*.25, (activity-slow)/45.,
                (initiation(z)-precursor)*rates[0], (precursor-rna)*rates[1],
                (rna-protein)*rates[2])

    n, m = len(net.nodes), len(net.genes)
    state = [np.zeros(size) for size in (n,n,m,m,m)]
    state[0][net.clamps] = clamp(0.)
    outputs = {t:i for i,t in enumerate(times)}
    curves = dict(genes=np.asarray(net.genes), minutes=times.copy(),
                  rna=np.zeros((len(times),m)), protein=np.zeros((len(times),m)))
    t = 0.
    for stop in np.union1d(times, driver[driver[:,0] <= times[-1],0]):
        while t < stop:
            end = min(stop, t+step)
            dt = end-t
            trial = [x+dt*v for x,v in zip(state, derivative(state), strict=True)]
            trial[0][net.clamps] = clamp(end)
            state = [.5*(x+y+dt*v) for x,y,v in zip(state, trial, derivative(trial), strict=True)]
            state[0][net.clamps] = trial[0][net.clamps]
            t = end
        if t in outputs:
            i = outputs[t]
            curves['rna'][i], curves['protein'][i] = state[3], state[4]
    if not all(np.isfinite(curves[k]).all() for k in ('rna','protein')):
        raise ArithmeticError('Nonfinite downstream state')
    return curves
