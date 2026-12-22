"""One-line historical stress tests with the pair as the sampling unit."""
from hashlib import sha256
from statistics import NormalDist

import numpy as np


def choose(pairs):
    """Reuse the same deterministic order when a pair occurs in several cell lines."""
    keys = sorted(set(pairs), key=lambda k: sha256(('314/'+k).encode()).digest())
    if len(keys) < 18:
        raise ValueError('Require at least 18 unique pairs')
    return keys[:18]


def summarize(pairs, names, loss, rivals, weights):
    """Return one reselected comparison plus every drug and pair omission."""
    n = len(pairs)
    if (len(set(pairs)) != n or len(set(names)) != len(names)
            or loss.shape != (n, len(names)) or weights.ndim != 2 or weights.shape[1] != n
            or not np.isfinite(loss).all() or loss.min() < 0 or len(weights) < 2
            or not np.allclose(weights.sum(1), 1.) or weights.min() < 0
            or not len(rivals) or min(rivals) < 0 or max(rivals) >= len(names)-1):
        raise ValueError('Require aligned pair losses, a separate nominee and normalized draws')
    other = np.ascontiguousarray(loss[:, rivals])
    model = loss[:, -1]
    point = other.mean(0)
    best = point.argmin()
    gain = point[best]-model.mean()
    # Limit memory while drawing exactly the same pairs for every predictor.
    reference = np.concatenate([(weights[i:i+256] @ other).min(1) for i in range(0, len(weights), 256)])
    if reference.min() <= 0. or point[best] <= 0.:
        raise ValueError('Relative comparisons require strictly positive rival losses')
    change = reference - weights @ model
    relative = 100.*change/reference
    alpha = .05/(314*315)
    # Exact standard deviation of each fixed difference under empirical pair resampling.
    margin = other-model[:, None]
    lower = margin.mean(0)-NormalDist().inv_cdf(1.-alpha)*margin.std(0)/np.sqrt(n)
    out = dict(nominee=names[-1], winner=names[rivals[best]], competitors=len(rivals),
               loss=model.mean(), rival_loss=point[best], gain=gain, percent=100.*gain/point[best],
               rank=1+int(np.sum(point < model.mean())), ties=int(np.sum(point == model.mean())),
               serial_normal_lower=lower.min(), draws=len(reference))
    for label, tail in [('95', 2.5), ('97_5', 1.25), ('99_375', .3125)]:
        for unit, vector in [('', change), ('pct_', relative)]:
            out['lower_'+unit+label], out['upper_'+unit+label] = np.percentile(vector, [tail, 100.-tail])
    for m in (0, 2, 5):
        out['above_'+str(m)] = bool(out['percent'] > m)
        out['lower_97_5_above_'+str(m)] = bool(out['lower_pct_97_5'] > m)
    # Multiplying each nominee loss by a constant is an affine map on relative gains.
    low = min(0., out['lower_pct_97_5'])
    out['cut_pct'] = -low/(1.-low/100.)
    omitted = {}
    for unit, members in [('pair', [{p} for p in pairs]), ('drug', [set(p.split('/')) for p in pairs])]:
        omitted[unit] = {}
        for label in sorted(set.union(*members)):
            keep = np.array([label not in group for group in members])
            if not keep.any():
                omitted[unit][label] = dict(pairs=0, winner=None, gain=None)
                continue
            remaining = other[keep].mean(0)
            j = remaining.argmin()
            omitted[unit][label] = dict(pairs=int(keep.sum()), winner=names[rivals[j]],
                                        gain=remaining[j]-model[keep].mean())
    return out, omitted
