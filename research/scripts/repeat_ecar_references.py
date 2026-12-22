"""Two-reference acidification estimates under every within-culture reference choice."""
from itertools import permutations

import numpy as np


def triples(n):
    """Two ordered reference wells and one other query well in the same culture."""
    if n < 4:
        raise ValueError('The historical task requires at least two remaining wells')
    return np.array(list(permutations(range(n), 3)), dtype=int)


def panel(x, y, culture, order):
    """Reconstruct the original 49 features and the reference contrast for every query."""
    if (x.shape != (len(y), 8) or order.ndim != 2 or order.shape[1] != 3
            or order.dtype.kind not in 'ui' or order.min() < 0 or order.max() >= len(y)
            or np.any(np.diff(np.sort(order, axis=1), axis=1) == 0)):
        raise ValueError('Require disjoint references and query within each triplet')
    i, j, k = order.T
    state = np.insert(x, 3, x[:, 1]-x[:, 2], axis=1)
    first, second, query = state[i], state[j], state[k]
    mean = .5*(first+second)
    levels = np.column_stack((y[i], y[j]))
    distance = np.stack((query-first, query-second), axis=1)
    place = np.linalg.norm(distance[:, :, 7:], axis=2).argmin(1)
    basal = abs(distance[:, :, 0]).argmin(1)
    ratio = (abs(query[:, :4])+1)/(.5*(abs(first[:, :4])+abs(second[:, :4]))+1)
    stim = np.broadcast_to([float(k in culture) for k in ('40', '_T', '_B')], (len(k), 3))
    row = np.arange(len(order))
    measurements = np.column_stack((query, mean, query-mean, levels, levels.mean(1),
                                    levels[row, place], levels[row, basal], ratio.clip(.2, 5),
                                    abs(y[j]-y[i]), abs(second-first), stim))
    return measurements, np.column_stack((second-first, y[j]-y[i]))


def features(a, g):
    """Start from the reference-only gradient in study 254 and learn residual corrections."""
    delta = a[:, 18:27]
    rate = ((a[:, 29]-a[:, 9])/(30+abs(a[:, 12]))).clip(0, .3)
    scale = np.array([3., 5.])
    span = g[:, [0, 3]]/scale
    leverage = ((delta[:, [0, 3]]/scale*span).sum(1)/(8+(span**2).sum(1))).clip(-.75, .75)

    def prior(z):
        return z[:, 0]+z[:, 4]+rate*(.5*z[:, 3]+.25*z[:, 1])

    adjustment = leverage*(g[:, -1]-prior(g))
    offset = prior(delta)+adjustment
    # Learn corrections to the two temporal measurements and to oxygen compensation.
    errors = delta - leverage[:, None]*g[:, :9]
    return np.column_stack((offset, errors[:, 0]/3, errors[:, 4]/.75, errors[:, 3]/5,
                            errors[:, 1]/12, errors[:, 5]/5, errors[:, 6]/5, adjustment/2,
                            (rate-.15)*errors[:, 0], rate*errors[:, 3]))


def fit(a, g, y, mass):
    """Learn a small correction on all source triplets without increasing any block's mass."""
    if (len(a) != len(g) or y.shape != (len(a),) or mass.shape != y.shape or mass.min() <= 0
            or not np.isfinite(y).all() or not np.isfinite(mass).all()):
        raise ValueError('Require one outcome and positive training weight per source triplet')
    basis = features(a, g)
    z = basis[:, 1:]
    response = y-a[:, 29]-basis[:, 0]
    weights = mass/mass.sum()
    coef = np.zeros(z.shape[1])
    for _ in range(10):
        left = z.T*(weights/np.maximum(1., abs(response-z @ coef)/2))
        coef = np.linalg.solve(left @ z+.5*np.eye(len(coef)), left @ response)
    return coef


def predict(coef, a, g):
    basis = features(a, g)
    return a[:, 29]+basis[:, 0]+basis[:, 1:] @ coef
