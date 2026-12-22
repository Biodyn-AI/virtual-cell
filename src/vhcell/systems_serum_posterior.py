"""Study 755. A reference reliability model and a mixed distribution of RNA contrasts."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier
from xgboost import XGBRegressor


MODES = ('posterior', 'no_recovery', 'degree_only', 'no_programs',
         'no_transcript', 'assay_alone', 'no_reference')
EXPERTS = ('mixed_median', 'detected_median', 'direct_median', 'direct_mean')
QUANTILES = np.array([.1, .3, .5, .7, .9])


def mixed_median(p, estimates):
    """Project zero onto the nonzero quantile interval straddling the atom."""
    if (p.ndim != 1 or estimates.shape != (len(p), len(QUANTILES))
            or not np.isfinite(estimates).all() or not np.all((0 <= p) & (p <= 1))):
        raise ValueError('Invalid conditional distribution')
    values = np.sort(estimates, axis=1)
    upper = np.minimum(.5/np.maximum(1.-p, .5), 1.)

    def interpolate(q):
        pos = np.clip((q-.1)*5., 0, 4)
        i = np.minimum(pos.astype(int), 3)
        rows = np.arange(len(pos))
        return values[rows, i] + (pos-i)*(values[rows, i+1]-values[rows, i])

    point = np.clip(0., interpolate(1.-upper), interpolate(upper))
    return np.where(p >= .5, 0., point)


def recovery_targets(x):
    """Predict a different lower-serum pair without using a higher-serum sample."""
    level = x[:, :, :2].mean(2)
    views = np.stack((x[:, :, 2], level), axis=-1)
    labels = []
    for i in range(x.shape[1]):
        others = views[:, np.arange(x.shape[1]) != i]
        error = np.abs(others - views[:, i:i+1])
        labels.append(np.concatenate((others.mean(1), error.mean(1)), axis=1))
    return np.stack(labels, axis=1)


def recovery(inputs, targets, groups):
    """Exclude the entire query group when generating nuisance training features."""
    n, r, width = inputs.shape
    if groups.shape != (n,) or len(np.unique(groups)) < 2 or targets.shape != (n, r, 4):
        raise ValueError('Invalid recovery split')

    def fit(mask):
        forest = ExtraTreesRegressor(n_estimators=48, min_samples_leaf=40,
                                     max_features=.55, random_state=755, n_jobs=1)
        return forest.fit(inputs[mask].reshape(-1, width), targets[mask].reshape(-1, 4))

    estimates = np.empty_like(targets)
    for group in np.unique(groups):
        held = groups == group
        model = fit(~held)
        estimates[held] = model.predict(inputs[held].reshape(-1, width)).reshape(-1, r, 4)
    return estimates, fit(np.ones(n, bool))


def design(x, indices, blocks, mode, rotation=None):
    """Rotate a single test view or assemble all training views on a gene-major axis."""
    n, r = x.shape[:2]
    if mode not in MODES or n != len(indices):
        raise ValueError('Unknown mode or gene axis')
    layers = [np.broadcast_to(np.eye(r), (n, r, r))]
    if mode != 'no_reference':
        layers.append(x)
    names = ['source', 'estradiol', 'architecture', 'degree', 'embedding']
    if mode == 'assay_alone':
        names = []
    if mode == 'no_transcript':
        names.remove('architecture')
    if mode in ('degree_only', 'no_programs'):
        names.remove('embedding')
    if mode == 'no_programs':
        names.remove('degree')
    for key in names:
        z = blocks[key][indices]
        layers.append(np.broadcast_to(z[:, None], (n, r, z.shape[1])))
    if rotation is not None:
        return np.column_stack([layer[:, rotation] for layer in layers])
    return np.concatenate(layers, axis=2)


def _extend(features, x, estimated):
    return np.column_stack((features, estimated, x[:, 2]-estimated[:, 0],
                            x[:, :2].mean(1)-estimated[:, 1]))


def _regressor(objective, **kwargs):
    return XGBRegressor(objective=objective, n_estimators=75, max_depth=4, max_bin=96,
                        min_child_weight=60, learning_rate=.07, subsample=.9,
                        colsample_bytree=.85, tree_method='hist', n_jobs=1,
                        random_state=755, **kwargs)


def fit(train, groups, x, y, blocks, mode):
    """Return one query function. No raw target laboratory packet is accepted."""
    n, r = y.shape
    if (x.shape != (n, r, 6) or r not in (2, 4) or groups.shape != (n,)
            or len(np.unique(train)) != n or not np.isfinite(y).all()):
        raise ValueError('Inconsistent training data')
    inputs = design(x, train, blocks, mode)
    rows = inputs.reshape(n*r, -1)
    forest = None
    if mode not in ('no_recovery', 'no_reference'):
        nuisance, forest = recovery(inputs, recovery_targets(x), groups)
        rows = _extend(rows, x.reshape(-1, 6), nuisance.reshape(-1, 4))
    target = y.ravel()
    nonzero = target != 0.
    probability = None
    quantile = None
    if nonzero.any() and not nonzero.all():
        probability = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=10,
            learning_rate=.07, l2_regularization=4., max_bins=96, min_samples_leaf=80,
            early_stopping=False, random_state=755).fit(rows, ~nonzero)
    if nonzero.any():
        quantile = _regressor('reg:quantileerror', quantile_alpha=QUANTILES)
        quantile.fit(rows[nonzero], target[nonzero])
    median = _regressor('reg:absoluteerror').fit(rows, target)
    mean = _regressor('reg:squarederror').fit(rows, target)

    def predict(indices, pair, rotation, *, diagnostics=False):
        if (pair.shape != (len(indices), 6) or rotation not in range(r)
                or np.intersect1d(train, indices).size or not np.isfinite(pair).all()):
            raise ValueError('Expected one rotation of unseen genes')
        # Broadcast one visible pair solely to index the rotation indicator.
        view = np.broadcast_to(pair[:, None], (len(indices), r, 6))
        query = design(view, indices, blocks, mode, rotation)
        estimated = np.empty((len(indices), 0))
        if forest is not None:
            estimated = forest.predict(query)
            query = _extend(query, pair, estimated)
        p = (np.full(len(indices), float(not nonzero.any())) if probability is None
             else probability.predict_proba(query)[:, 1])
        q = (np.zeros((len(indices), 5)) if quantile is None
             else np.sort(quantile.predict(query).astype(float), axis=1))
        points = np.column_stack((mixed_median(p, q), q[:, 2],
                                  median.predict(query), mean.predict(query)))
        if diagnostics:
            return points, dict(probability=p, quantiles=q, nuisance=estimated)
        return points
    return predict
