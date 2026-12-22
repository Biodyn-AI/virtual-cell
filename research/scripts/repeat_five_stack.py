"""Learn shared midrank weights using only other laboratories' outcomes."""
import numpy as np

from scripts.repeat_convex_audit import optimum
from scripts.repeat_percentile_projection import project
from scripts.repeat_percentile_score import percentile


METHODS = ('ordinary', 'no_disagreement', 'no_lab', 'low_penalty', 'high_penalty',
           'convex', 'stack')


def design(forecasts, names, references):
    """Combine a person's paired tie frequency and observed predictor disagreements."""
    if (names[0] != 'constant' or len(names) != len(set(names))
            or references.shape != (len(forecasts), 128, 6)):
        raise ValueError('Require distinct predictors starting with constant and 128 paired examples')
    direct = names.index('direct')
    pooled = [names.index(k) for k in ('extra_8', 'forest_8', 'direct_kernel')]
    features = []
    summaries = np.empty((len(forecasts), 6, 5))
    for i, (p, measured) in enumerate(zip(forecasts, references, strict=True)):
        if p.ndim != 3 or p.shape[::2] != (len(names), 6) or not np.isfinite(p).all():
            raise ValueError('Forecast roster or marker count mismatch')
        features.append((p[1:]-.5).transpose(1, 2, 0))
        summaries[i, :, 0] = 1-12*percentile(measured).var(0)
        summaries[i, :, 1] = 6*p[direct].std(0)
        summaries[i, :, 2] = np.mean((p[direct]-p[pooled].mean(0))**2, 0)
    # Pool squared differences before scaling, with equal weight per person.
    summaries[:, :, 3] = summaries[:, :, 2].mean(0)
    summaries[:, :, 4] = summaries[:, :, 2].mean()
    summaries[:, :, 2:] = 10*np.sqrt(summaries[:, :, 2:])
    return features, summaries


def expand(features, summary):
    return np.concatenate([features, *(features*s[:, None] for s in summary.T)], axis=2)


def moment(x, target):
    """One equally weighted participant, with the centered target in the last column."""
    if x.shape[:2] != target.shape or target.shape[1] != 6:
        raise ValueError('Wrong query group')
    rows = np.column_stack((x.reshape(target.size, -1), target.ravel()-.5))
    return rows.T @ rows / len(rows)


def fits(grams, exclude=None):
    """Omit the held laboratory before doing any arithmetic on the training statistics."""
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown held laboratory')
    g = np.mean([value for site,value in grams.items() if site != exclude], axis=0)
    p = len(g)-1
    k = p//6
    base_penalty = 1.e-5
    if k*6 != p or not np.isfinite(g).all():
        raise ValueError('Expected six complete blocks')

    def ridge(blocks=6, penalty=3.e-4):
        width = k*blocks
        diag = np.full(width, penalty)
        diag[:k] = base_penalty
        w = np.zeros(p)
        w[:width] = np.linalg.solve(g[:width, :width]+np.diag(diag), g[:width, -1])
        return w

    # Residual second moment of each unmodified forecast, including constant.
    residual = np.zeros((p+1, k+1))
    residual[:k, :k] = np.eye(k)
    residual[-1] = -1.
    simplex = residual.T @ g @ residual + base_penalty*np.eye(k+1)
    weights, _, _ = optimum(simplex)
    convex = np.zeros(p)
    convex[:k] = weights[:-1]
    return dict(ordinary=ridge(1), no_disagreement=ridge(3), no_lab=ridge(4),
                low_penalty=ridge(penalty=3.e-5), high_penalty=ridge(penalty=.003),
                convex=convex, stack=ridge())


def project_all(x, weights):
    estimates = .5 + x @ np.column_stack(list(weights.values()))
    return {key:project(estimates[:, :, i]) for i,key in enumerate(weights)}
