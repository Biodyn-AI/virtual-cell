"""Combine cross-fitted archived protein forecasts with native kinetics and original public models."""
import io
import sys

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def convex_weights(inputs, target, prior):
    prior = np.asarray(prior, float)
    if not np.isfinite(inputs).all() or inputs.shape != (len(target), len(prior)) or min(prior) <= 0:
        raise ValueError('Require finite cross-fitted components and positive family priors')
    np.testing.assert_allclose(prior.sum(), 1.)
    penalty = .0005 * np.sqrt(50 / len(target))
    def objective(weights):
        residual = inputs @ weights - target
        smooth = np.hypot(residual, .003)
        shift = (weights - prior) / prior
        value = smooth.mean() + penalty * (shift @ (weights - prior))
        gradient = inputs.T @ (residual / smooth) / len(target) + 2 * penalty * shift
        return value, gradient
    solution = minimize(objective, prior, jac=True, method='SLSQP', bounds=[(0., 1.)]*len(prior),
                        constraints=[dict(type='eq', fun=lambda w: w.sum()-1, jac=lambda w: np.ones(len(w)))],
                        options=dict(maxiter=300, ftol=1e-12))
    if not solution.success or abs(solution.x.sum()-1) > 1e-7 or solution.x.min() < -1e-9:
        raise ValueError('Source mixture did not converge: '+solution.message)
    return solution.x


def issue(packet, fit_transport):
    with np.load(packet) as b:
        x, projection, target = b['x'], b['projection'], b['target']
        train, held, folds = b['train'], b['held'], b['folds']
        source_names = b['source_names'].tolist()
        original_oof, original_pred, expected = b['oof'], b['prediction'], b['source_reference']
        ids = b['ids']
    def calibrated(fit, query):
        estimates = fit_transport(x, projection, target, fit, query)
        # A source without four measured training genes in a fold uses the native early-only fallback.
        return np.column_stack([estimates.get(name, estimates['isotonic']) for name in source_names])
    source_held = calibrated(train, held)
    np.testing.assert_allclose(source_held, expected, rtol=0, atol=2e-7)
    source_oof = np.full((len(train), len(source_names)), np.nan)
    for fold in range(3):
        removed = train & (folds == fold)
        source_oof[removed] = calibrated(train & ~removed, removed)
    if not np.isfinite(source_oof[train]).all() or np.isfinite(target[held]).any():
        raise ValueError('Incorrect out-of-fold or held target coverage')
    a = len(source_names)
    oof = np.column_stack([original_oof, source_oof[train]])
    query = np.column_stack([original_pred, source_held])
    y = target[train]
    all_components = np.arange(3 + a)
    derived = {}
    allocations = {}
    for label, columns, prior in [
        ('archive_stack', all_components, [1/3, 1/6, 1/6]+[1/(3*a)]*a),
        ('archive_stack_no_kinetic', all_components[1:], [1/4, 1/4]+[1/(2*a)]*a),
        ('archive_stack_no_history', all_components[:3], [1/2, 1/4, 1/4]),
        ('archive_stack_history_only', all_components[3:], [1/a]*a),
    ]:
        weights = convex_weights(oof[:, columns], y, prior)
        derived[label] = query[:, columns] @ weights
        stored = np.zeros(3 + a); stored[columns] = weights; allocations[label] = stored
    best = np.abs(source_oof[train]-y[:, None]).mean(0).argmin()
    derived['archive_best_calibration'] = source_held[:, best]
    derived['archive_equal'] = query.mean(1)
    competitors = {
        'archive_ridge': make_pipeline(StandardScaler(), Ridge(alpha=10)),
        'archive_extra_trees': ExtraTreesRegressor(n_estimators=128, min_samples_leaf=8, max_features=.8, random_state=42, n_jobs=1),
        'archive_boost': HistGradientBoostingRegressor(loss='absolute_error', max_iter=100, max_leaf_nodes=15,
                                                      min_samples_leaf=20, l2_regularization=1., random_state=42),
    }
    for label, model in competitors.items():
        derived[label] = np.clip(model.fit(oof, y).predict(query), 0, 1)
    return dict(ids=ids, names=np.array(list(derived)), values=np.column_stack(list(derived.values())),
                allocation_names=np.array(list(allocations)), weights=np.array(list(allocations.values())),
                fold_sources=source_oof[train], full_sources=source_held,
                source_check_maximum=np.max(abs(source_held-expected), axis=0))


if __name__ == '__main__':
    from repeat_turnover_timed import fit_transport

    out = io.BytesIO()
    np.savez_compressed(out, **issue(io.BytesIO(sys.stdin.buffer.read()), fit_transport))
    sys.stdout.buffer.write(out.getvalue())
