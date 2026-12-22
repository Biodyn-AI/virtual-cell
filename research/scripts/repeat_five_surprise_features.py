"""Cross-fitted conditional midranks and tie masses from the five visible counts."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor


def _law(y, value, positive, leaves, nodes, fallback):
    """Sum empirical leaf probabilities before conditioning the mixture on selection."""
    levels, codes = np.unique(y, return_inverse=True)
    lo = levels.searchsorted(value)
    hi = levels.searchsorted(value, side='right')
    width = len(levels) + 1
    mass = np.zeros((3, len(value)))
    for leaf, node in zip(leaves.T, nodes.T, strict=True):
        # Sort by leaf first and focal count second. Each search reads the
        # requested CDF for all cells, without building a cell-by-cell matrix.
        sizes = np.bincount(leaf)
        below = sizes.cumsum()[node] - sizes[node]
        removed = np.bincount(leaf[y == 0], minlength=len(sizes))[node] * positive
        keys = np.sort(width * leaf + codes)
        left = keys.searchsorted(width * node + lo)
        right = keys.searchsorted(width * node + hi)
        mass += np.array([left - below - removed, right - left, sizes[node] - removed]) / sizes[node]
    less, equal, total = mass
    valid = total > 0
    out = fallback.copy()
    out[valid, 0] = (2*less[valid]+equal[valid])/total[valid] - 1
    out[valid, 1] = equal[valid]/total[valid]
    return out


def _literal(y, value, positive, weights):
    """Direct weighted empirical probabilities, including both zero-mass fallbacks."""
    if positive:
        weights = weights * (y > 0)
        if not weights.any():
            weights = (y > 0).astype(float)
            if not weights.any():
                return np.array([np.sign(value-1), float(value == 1)])
    weights = weights / weights.sum()
    return np.array([weights @ np.sign(value-y), weights @ (value == y)])


def features(x, count):
    """Estimate each focal count's law from the other four in held people.

    Support occupies the first count rows per person. Only other participant
    groups' support rows may affect a tree, its leaf laws or the marginal law.
    """
    x = np.asarray(x, dtype=np.float64)
    if (x.ndim != 3 or x.shape[2] != 5 or len(x) < 3 or not isinstance(count, (int, np.integer))
            or count not in (64, 96, 128) or x.shape[1] <= count or not np.isfinite(x).all()
            or np.any(x < 0) or np.any(x != np.floor(x)) or not x.any(axis=2).all()):
        raise ValueError('Require three participant groups, complete 5-count rows and a query')
    n, rows, _ = x.shape
    conditional = np.empty((n, rows, 10))
    marginal = np.empty_like(conditional)
    gap = 0.
    for group in range(3):
        held = np.arange(n) % 3 == group
        train = x[~held, :count].reshape(-1, 5)
        test = x[held].reshape(-1, 5)
        # One unpartitioned leaf gives the whole training population.
        single = np.zeros((len(train), 1), dtype=int)
        pooled = np.zeros((len(test), 1), dtype=int)
        sample = np.arange(0, len(test), rows)[:, None] + [0, count]
        for j in range(5):
            y, value = train[:, j], test[:, j]
            predictors = np.log1p(np.delete(train, j, axis=1))
            queries = np.log1p(np.delete(test, j, axis=1))
            positive = ~queries.any(axis=1)
            forest = ExtraTreesRegressor(n_estimators=32, min_samples_leaf=16, max_features=1.,
                                         bootstrap=False, n_jobs=1, random_state=58800 + 5*group + j)
            forest.fit(predictors, np.log1p(y))
            leaves, nodes = forest.apply(predictors), forest.apply(queries)
            unit = np.column_stack((np.sign(value-1), value == 1))
            base = _law(y, value, positive, single, pooled, unit)
            fitted = _law(y, value, positive, leaves, nodes, base)
            for i in sample.ravel():
                hit = leaves == nodes[i]
                weights = np.einsum('it,t->i', hit, 1./hit.sum(axis=0)) / hit.shape[1]
                for estimate, w in ((fitted, weights), (base, np.ones(len(y)))):
                    reference = _literal(y, value[i], positive[i], w)
                    gap = max(gap, float(np.max(np.abs(estimate[i] - reference))))
            for output, law in ((conditional, fitted), (marginal, base)):
                output[held, :, j] = law[:, 0].reshape(-1, rows)
                output[held, :, j+5] = law[:, 1].reshape(-1, rows)
    if gap > 1e-10 or not all(np.isfinite(a).all() for a in (conditional, marginal)):
        raise ArithmeticError('Unverified empirical probabilities')
    return conditional, marginal, gap
