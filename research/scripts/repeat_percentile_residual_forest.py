"""Nonlinear error directions from held reference blocks in the receiving laboratory."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from scripts.repeat_percentile_score import percentile


ARMS = ['forest_personal', 'forest_peers', 'forest_visible', 'forest_permuted',
        'forest_strong', 'residual_forest']


def features(counts, first, second):
    """Remove self comparisons to align blocks of different sizes."""
    n = len(counts)
    if n < 2 or counts.shape != (n, 6) or first.shape != counts.shape or second.shape != counts.shape:
        raise ValueError('Require matching six-marker cells')
    scale = n/(n-1)
    logged = np.log1p(counts.astype(float))
    depth = np.log1p(counts.astype(float).sum(1, keepdims=True))
    def standard(x):
        return (x - x.mean(0)) / x.std(0).clip(.25)
    average = (.5*(first+second)-.5)*scale
    x = np.column_stack((standard(logged), (percentile(counts)-.5)*scale, standard(depth),
                         average, (second-first)*scale))
    return x, average


def directions(counts, held, queries, *, visible=False, permute=False, trees=64):
    """Fit one personal model per leaf size and separate banks omitting each peer fold."""
    n = len(counts)
    if n < 4 or counts.shape != (n, 128, 6) or held.shape != (n, 4, 128, 6) or len(queries) != n:
        raise ValueError('Require aligned reference rotations and at least four people')
    width = 13 if visible else 25
    rng = np.random.default_rng(35401)
    rows, responses = [], []
    for x, (first, _, second, truth) in zip(counts, held, strict=True):
        for start in range(0, 128, 32):
            idx = slice(start, start+32)
            design, center = features(x[idx], first[idx], second[idx])
            y = (truth[idx]-.5)*(32/31)
            values = np.column_stack((y-center, y))
            rows.append(design[:, :width])
            responses.append(rng.permutation(values) if permute else values)
    x = np.vstack(rows)
    y = np.vstack(responses)
    owner = np.repeat(np.arange(n), 128)
    query_rows = [features(*q) for q in queries]
    def learn(mask, leaf, direct=False):
        target = y[mask, 6:] if direct else y[mask, :6]
        reg = ExtraTreesRegressor(n_estimators=trees, min_samples_leaf=leaf,
                                  max_features=.5, n_jobs=1, random_state=354)
        return reg.fit(x[mask], target)

    output = [None]*n
    for fold in range(4):
        # Exclude every reference cell of each recipient in this fold.
        peers = owner % 4 != fold
        fits = [learn(peers, leaf, direct) for direct in (False, True) for leaf in (16, 64)]
        for i in range(fold, n, 4):
            q, center = query_rows[i]
            own = [learn(owner == i, leaf) for leaf in (4, 16)]
            values = np.dstack([model.predict(q[:, :width]) for model in own+fits])
            values[:, :, 4:] -= center[:, :, None]
            output[i] = (values-values.mean(0)) * ((len(q)-1)/len(q))
    return output


def solve(gram, active, penalty):
    """Fit all selected coefficients with a penalty scaled to each direction."""
    if gram.shape != (7, 7) or not np.isfinite(gram).all() or penalty <= 0.:
        raise ValueError('Require a finite seven-column residual product and positive penalty')
    index = np.array(active)+1
    matrix = gram[np.ix_(index, index)]
    system = matrix + penalty*np.diag(np.diag(matrix).clip(1.e-8))
    weights = np.zeros(6)
    rhs = -gram[index, 0]
    weights[active] = np.linalg.solve(system, rhs)
    if np.max(abs(system @ weights[active]-rhs)) > 1e-12:
        raise ArithmeticError('Transfer fit failed the gradient check')
    return weights
