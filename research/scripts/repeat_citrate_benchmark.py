"""Generate equal-input baselines for a six-channel citrate reconstruction."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.repeat_citrate_condensation import (
    blend_precursors, fit_condensation, normalized, predict_citrate,
)


NOMINATED = 'condensation/2/1/1'
SITES = ('Michigan', 'Texas')


def fixed_zero(x, shape):
    """Constrain a predicted heavy-channel shape to a measured unlabeled fraction."""
    values = np.maximum(0., np.broadcast_to(shape, (len(x), 6)))
    return np.column_stack([x[:, -1], normalized(values) * (1 - x[:, -1, None])])


def chemistry(fit, x):
    for shape, share, acetyl in itertools.product((0, .5, 2), (0, .5, .75, 1), (0, .5, 1)):
        yield f'condensation/{shape}/{share}/{acetyl}', predict_citrate(
            fit, x, shape_prior=shape, share_prior=share, acetyl_from_lactate=acetyl)


def development(x, y, donors):
    errors = []
    for group in np.unique(donors):
        keep = donors != group
        calibrated = fit_condensation(x[keep], y[keep])
        errors.append({
            method: .5 * np.abs(forecast - y[~keep]).sum(axis=1).mean()
            for method, forecast in chemistry(calibrated, x[~keep])
        })
    return {name: float(np.mean([row[name] for row in errors])) for name in errors[0]}


def prior_rivals(x, y, q):
    yield 'training_mean', fixed_zero(q, y[:, 1:].mean(axis=0))
    yield 'training_median', fixed_zero(q, np.median(y[:, 1:], axis=0))
    yield 'training_mean_shape', fixed_zero(q, normalized(y[:, 1:]).mean(axis=0))
    yield 'malate_copy', fixed_zero(q, np.pad(q[:, 5:9], ((0, 0), (0, 2))))
    yield 'lactate_copy', fixed_zero(q, np.pad(q[:, 1:4], ((0, 0), (0, 3))))
    yield 'first_turn', fixed_zero(q, [0., 1., 0., 0., 0., 0.])
    # A direct carbon-loss model bypasses estimation of acetyl enrichment from M+0.
    single = 2 * (q[:, 1] + q[:, 2]) / 3
    double = q[:, 3] + q[:, 2] / 3
    acetyl = np.column_stack([1 - single - double, single, double])
    pure = blend_precursors(q[:, 4:9], acetyl)
    yield 'unconstrained_condensation', fixed_zero(q, pure[:, 1:])
    train_mal = np.pad(normalized(x[:, 5:9]), ((0, 0), (0, 2)))
    test_mal = np.pad(normalized(q[:, 5:9]), ((0, 0), (0, 2)))
    yield 'prior_channel_change', fixed_zero(q, test_mal + np.mean(normalized(y[:, 1:]) - train_mal, axis=0))
    ratio = np.log((normalized(y[:, 1:]) + .005) / (train_mal + .005))
    yield 'prior_log_change', fixed_zero(q, (test_mal + .005) * np.exp(ratio.mean(axis=0)))
    # Fit the previous common-channel risk correction on the same six-bin representation.
    from repeat_isotope_risk import predict
    anchors = [dict(reference=[row[4], *row[5:9], 0., 0.], zero=row[-1], observed=truth)
               for row, truth in zip(x, y)]
    corrected = [predict(dict(reference=[row[4], *row[5:9], 0., 0.], zero=row[-1]), anchors)
                 for row in q]
    yield 'prior_channel_risk', np.stack(corrected)


def estimators():
    for alpha in (.01, .1, 1, 10, 100):
        yield f'ridge_{alpha}', make_pipeline(StandardScaler(), Ridge(alpha))
    for k in (1, 3, 5, 10):
        yield f'neighbors_{k}', make_pipeline(StandardScaler(), KNeighborsRegressor(k, weights='distance'))
    yield 'extra_trees', ExtraTreesRegressor(n_estimators=256, min_samples_leaf=2, random_state=314)
    yield 'random_forest', RandomForestRegressor(n_estimators=256, min_samples_leaf=2, random_state=314)


def learned_rivals(x, y, q, fit, weights=None):
    anchor = dict(chemistry(fit, np.vstack([x, q])))[NOMINATED][:, 1:]
    tx = np.vstack([x, q])
    # Relative profiles remove the dependence on net label uptake.
    features = np.column_stack([tx, normalized(tx[:, 1:4]), normalized(tx[:, 5:9])])
    train, query = features[:len(x)], features[len(x):]
    for name in ('absolute', 'relative', 'residual'):
        target = normalized(y[:, 1:]) if name == 'relative' else y[:, 1:]
        adjustment = 0.
        if name == 'residual':
            target = target - anchor[:len(x)]
            adjustment = anchor[len(x):]
        for tag, estimator in estimators():
            output = estimator.fit(train, target).predict(query)
            yield f'{tag}/{name}', fixed_zero(q, output + adjustment)
        if weights is not None:
            from scripts.repeat_rna_tabdpt_retention import original_tabdpt
            forecasts = [original_tabdpt(train, col, query, weights, 'cpu') for col in target.T]
            for summary in ('mean', 'median'):
                channels = np.column_stack([v[summary] for v in forecasts])
                yield f'TabDPT/{name}/{summary}', fixed_zero(q, channels + adjustment)


def issue(root, weights):
    with np.load(root / 'clinical_development.npz') as data:
        x, y, donors = data['x'], data['y'], data['donors']
    cv = development(x, y, donors)
    assert min(cv, key=cv.get) == NOMINATED
    fit = fit_condensation(x, y)
    (root / 'model.json').write_text(json.dumps(fit, indent=2) + '\n')
    (root / 'source_cv.json').write_text(json.dumps(cv, indent=2) + '\n')
    if hashlib.sha256(weights.read_bytes()).hexdigest() != '97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb':
        raise ValueError('Different TabDPT model')
    for site in SITES:
        with np.load(root / f'{site}_inputs.npz') as data:
            q, ids = data['x'], data['ids']
        methods = dict(chemistry(fit, q))
        methods.update(prior_rivals(x, y, q))
        methods.update(learned_rivals(x, y, q, fit, weights))
        for hours in (6, 24):
            with np.load(root / f'chen_{hours}.npz') as panel:
                source_fit = fit_condensation(panel['x'], panel['y'])
                methods[f'cell_line_prior_{hours}'] = predict_citrate(
                    source_fit, q, shape_prior=2, share_prior=1)
        forecast = np.stack(list(methods.values()), axis=1)
        assert np.isfinite(forecast).all() and forecast.min() >= 0
        np.testing.assert_allclose(forecast.sum(axis=2), 1)
        np.testing.assert_allclose(forecast[:, :, 0], np.broadcast_to(q[:, -1, None], forecast.shape[:2]))
        np.savez_compressed(root / f'{site}_forecasts.npz', ids=ids, methods=list(methods), forecast=forecast)
        print(site, forecast.shape, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('tabdpt_weights', type=Path)
    args = parser.parse_args()
    issue(args.directory, args.tabdpt_weights)
