"""Cross-chromosome predictors of recurring input changes and polysome response."""
import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


NOMINEE = 'program_adjusted'
METHODS = [NOMINEE, 'program_raw', 'program_transport', 'program_ridge', 'program_mean',
           'program_median', 'no_programs', 'no_networks', 'no_profiles', 'permuted_programs',
           'direct_program', 'index_slope']


def project(mapping, fit, query, signal):
    """Use normalized signed memberships or dense feature-space ridge."""
    x = mapping[fit]
    if sparse.issparse(x):
        support = x.multiply(x).sum(axis=0).A1
        effects = (x.T @ signal[fit]) / (5. + support[:, None])
    else:
        effects = np.linalg.solve(x.T @ x + 1500. * np.eye(x.shape[1]), x.T @ signal[fit])
    return mapping[query] @ effects


def shuffle(priors, groups):
    order = np.arange(len(groups))
    rng = np.random.default_rng(830)
    for k in range(4):
        subset = order[groups == k]
        order[groups == k] = rng.permutation(subset)
    return tuple(layer[order] for layer in priors)


def programs(d, groups, outer, priors):
    """Project the mean and current-index changes without using the query fold."""
    signal = np.column_stack((d.mean(axis=1), d))
    features = np.empty((*d.shape, 2 * len(priors)))
    for k in range(4):
        query = groups == k
        fit = (groups != outer) & ~query
        for j, layer in enumerate(priors):
            estimate = project(layer, fit, query, signal)
            features[query, :, 2*j] = estimate[:, :1]
            features[query, :, 2*j+1] = estimate[:, 1:]
    return features


def transport(t, p, d):
    """Move a stabilized count ratio between fractions before converting back to log2."""
    # A shift d in log2(1 + T) implies a factor 1 + (2^d - 1) * (1 + 1/T).
    # Stabilize both underlying normalized counts by adding one to avoid dividing by zero.
    elasticity = (1 + np.exp2(-t)) / (1 + np.exp2(-p))
    ratio = 1 + elasticity * np.expm1(np.log(2.) * d)
    moved = np.log2(np.maximum(ratio, np.finfo(float).tiny))
    return d + np.clip(moved - d, -.5 * np.abs(d), .5 * np.abs(d))


def _tree(x, y, z, objective):
    reg = XGBRegressor(objective=objective, tree_method='hist', max_depth=4,
                       n_estimators=90, learning_rate=.08, reg_lambda=10.,
                       n_jobs=1, random_state=830)
    return reg.fit(x, y).predict(z)


def fold(visible, groups, outer, q, bio, priors):
    r, n, width = visible.shape
    if (r not in (2, 3) or width != 3 or groups.shape != (n,) or set(groups) != set(range(4))
            or outer not in range(4) or bio.shape != (n, 8) or len(priors) != 5
            or any(layer.shape[0] != n for layer in priors) or q not in (.1, 1.)
            or not np.isfinite(visible).all() or visible.min() < 0):
        raise ValueError('Invalid visible assay or prior dimensions')
    held = groups == outer
    values = visible.transpose(1, 0, 2)
    train = values[~held]
    if not (train > 0).any(0).all():
        raise ValueError('Missing positive library counts')
    scale = np.nanmedian(np.where(train > 0, train, np.nan), axis=0)
    levels = np.log2(1 + values / (q * scale))
    t, p, exposed = np.moveaxis(levels, -1, 0)
    d = exposed - t
    observed = d[~held]
    index = np.arange(r)
    target = np.column_stack([observed[:, index != k].mean(1) for k in index])
    norm = (observed**2).sum(0)
    slope = (observed * target).sum(0) / np.maximum(norm, 1.e-10)
    base = d * slope
    y = (target - base[~held]).ravel()
    query = base[held].ravel()
    features = np.concatenate((levels, values > 0, d[..., None], (t - p)[..., None],
                               np.broadcast_to(bio[:, None, :], (n, r, 8)),
                               np.broadcast_to(np.eye(r), (n, r, r))), axis=2)
    context = programs(d, groups, outer, priors)

    def inputs(extra):
        expanded = np.concatenate((features, extra), axis=2)
        return tuple(expanded[mask].reshape(-1, expanded.shape[-1]) for mask in (~held, held))

    def estimate(extra):
        x, z = inputs(extra)
        scaler = StandardScaler().fit(x)
        ridge = Ridge(alpha=200.).fit(scaler.transform(x), y).predict(scaler.transform(z))
        return np.column_stack((ridge, _tree(x, y, z, 'reg:squarederror'),
                                _tree(x, y, z, 'reg:absoluteerror'))) + query[:, None]

    def correct(pred):
        return transport(t[held].ravel(), p[held].ravel(), pred)

    def ablate(extra):
        raw = estimate(extra) @ weights
        return .5 * (raw + correct(raw))

    weights = np.array([.25, .375, .375])
    separate = estimate(context)
    raw = separate @ weights
    moved = correct(raw)
    x, z = inputs(context)
    direct = _tree(x, target.ravel(), z, 'reg:absoluteerror')
    permuted = programs(d, groups, outer, shuffle(priors, groups))
    return np.column_stack((.5 * (raw + moved), raw, moved, separate,
                            ablate(context[:, :, :0]), ablate(context[:, :, 6:]),
                            ablate(context[:, :, :6]), ablate(permuted),
                            direct, query)).reshape(held.sum(), r, len(METHODS))
