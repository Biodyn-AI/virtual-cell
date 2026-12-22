"""Estimate mixtures of valid cumulative forecasts for seven held proteins."""
import numpy as np
from scripts.repeat_surface_score import GRID, WIDTHS

ANCHORS = ('consensus', 'stable', 'stable_bag', 'spectrum', 'spectrum_bag',
           'large_mean', 'starting_mean', 'population')
TRANSFORMS = ('maximum2', 'minimum2', 'median3', 'extremes4')


def validate(cdf):
    if (not np.isfinite(cdf).all() or cdf.min() < 0 or cdf.max() > 1
            or np.any(cdf[..., 1:] < cdf[..., :-1])):
        raise ValueError('Invalid cumulative probabilities')


def transforms(cdf):
    """Expand each forecast by four order-statistic CDFs, adjacent by parent."""
    validate(cdf)
    p = np.asarray(cdf, dtype=np.float64)
    # Symmetric forms avoid cancellation and keep endpoints exact.
    q = 1 - p
    median = np.where(p <= .5, p*p*(3-2*p), 1-q*q*(3-2*q))
    values = np.stack((p*p, p*(2-p), median, .5*(p**4 + (1-q**4))), axis=1)
    return values.reshape(-1, *p.shape[1:])


def statistics(cdf, counts):
    """Summarize one marker for exact squared CDF loss and random assignment."""
    if cdf.shape[1:] != (len(counts), len(WIDTHS)) or counts.ndim != 1 or not len(counts):
        raise ValueError('Expected cell counts and forecasts over the original grid')
    validate(cdf)
    truth = counts[:, None] <= GRID[:-1]
    error = np.subtract(cdf, truth, dtype=np.float64)
    error *= np.sqrt(WIDTHS)
    matrix = error.reshape(len(cdf), -1)
    gram = matrix @ matrix.T / len(counts)
    # A uniform permutation changes only the cross-term, linearly in the mixture.
    centered = (truth - truth.mean(0)) * WIDTHS
    gain = 2 * np.einsum('mct,ct->m', cdf, centered, dtype=np.float64) / len(counts)
    return gram, gain


METHODS = ('calibrated', 'common', 'separate', 'original', 'population_only', 'unpenalized')


def minimize_error(gram, prior, penalty):
    """Fully correct the active simplex face after each best-column step."""
    from scipy.optimize import minimize

    n = len(gram)
    start = np.eye(n)[prior]
    # On a simplex the constant and linear terms can be folded into the matrix.
    delta = np.eye(n) - start
    matrix = gram + penalty * (delta @ delta.T)
    matrix = (matrix + matrix.T) / 2 - matrix[prior, prior]
    w = start.copy()
    active = [prior]
    for iteration in range(10*n + 1):
        gradient = 2 * (matrix @ w)
        best = int(gradient.argmin())
        gap = float(w @ gradient - gradient[best])
        if gap <= 1e-12:
            break
        if best not in active:
            active.append(best)
        # Intersect the direction to the affine minimum with the first wall.
        # Removing the hit coordinate gives a smaller face for the next solve.
        while True:
            size = len(active)
            system = np.ones((size+1, size+1))
            system[:-1, :-1] = matrix[np.ix_(active, active)]
            system[-1, -1] = 0
            # Keep weak directions for nearly duplicated columns. Truncating a
            # small, nonzero singular value can leave a nonstationary solution.
            rhs = np.r_[np.zeros(size), 1.]
            try:
                solution = np.linalg.solve(system, rhs)[:-1]
            except np.linalg.LinAlgError:
                solution = np.linalg.lstsq(system, rhs, rcond=None)[0][:-1]
            if solution.min() >= -1e-13:
                w.fill(0)
                w[active] = np.maximum(0, solution)
                w /= w.sum()
                break
            before = w[active]
            ratio = np.full(size, np.inf)
            np.divide(before, before-solution, out=ratio, where=solution < 0)
            hit = int(ratio.argmin())
            w[active] = np.maximum(0, before + ratio[hit]*(solution-before))
            w[active.pop(hit)] = 0
    else:
        raise ArithmeticError('No simplex optimum')

    # Cross-check the loss with an independent general constrained solver.
    scale = min(1000., 1 / max(1e-12, abs(matrix).max()))
    other = minimize(lambda v: scale*(v @ matrix @ v), np.full(n, 1/n),
                     jac=lambda v: 2*scale*(matrix @ v), method='SLSQP',
                     bounds=[(0, 1)]*n,
                     constraints=dict(type='eq', fun=lambda v: v.sum()-1, jac=lambda v: np.ones(n)),
                     options=dict(ftol=1e-13, maxiter=2000))
    difference = float(other.x @ matrix @ other.x - w @ matrix @ w)
    if not other.success or abs(other.x.sum()-1) > 1e-9 or abs(difference) > 1e-9:
        raise ArithmeticError((other.message, difference))
    return w, dict(iterations=iteration, stationarity=gap, loss_difference=difference,
                   active=int(np.count_nonzero(w)))


def fit(panels, held, names):
    """Fit on equally weighted laboratory means. Never index the held matrix."""
    if held is not None and held not in panels:
        raise ValueError('Unknown test laboratory')
    gram = np.mean([panels[k] for k in sorted(panels) if k != held], axis=0)
    if gram.ndim != 3 or gram.shape[1:] != (len(names), len(names)) or not np.isfinite(gram).all():
        raise ValueError('Invalid training summaries')
    checks = []
    forecasts = {}
    population = names.index('population')
    for rule in ('calibrated', 'original', 'population_only', 'unpenalized'):
        eligible = np.arange(len(names))
        if rule == 'original':
            eligible = eligible[:population + 1]
        elif rule == 'population_only':
            eligible = [population] + [names.index('population:'+t) for t in TRANSFORMS]
        weights = np.zeros((len(gram)+1, len(names)))
        for j, matrix in enumerate([gram.mean(0), *gram]):
            reduced = matrix[np.ix_(eligible, eligible)]
            w, audit = minimize_error(reduced, list(eligible).index(population),
                                      0 if rule == 'unpenalized' else .0001)
            weights[j, eligible] = w
            checks.append(dict(rule=rule, marker=j-1, **audit))
        forecasts[rule] = (weights[0] + weights[1:]) / 2
        if rule == 'calibrated':
            forecasts['common'] = np.broadcast_to(weights[0], gram.shape[:2]).copy()
            forecasts['separate'] = weights[1:]
    return forecasts, checks


def predict(cdf, labels, expected, weights):
    """Apply one frozen rule without observations. Exclude all later forecasts."""
    if (cdf.ndim != 4 or cdf.shape[0] != len(labels) or len(labels) != len(set(labels))
            or len(expected) != len(set(expected)) or weights.shape != (cdf.shape[2], len(expected)+32)
            or not np.isfinite(weights).all() or weights.min() < 0
            or not np.allclose(weights.sum(1), 1, atol=1e-12, rtol=0)):
        raise ValueError('Invalid forecast inventory or weights')
    original = [labels.index(k) for k in expected]
    anchors = [expected.index(k) for k in ANCHORS]
    output = np.empty(cdf.shape[1:], dtype=np.float64)
    for j, mixture in enumerate(weights):
        base = cdf[original, :, j]
        validate(base)
        expanded = np.concatenate([base, transforms(base[anchors])])
        output[:, j] = np.einsum('m,mct->ct', mixture, expanded)
    return np.clip(output, 0, 1)
