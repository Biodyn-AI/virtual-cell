"""Calibrate protein retention mixtures against disjoint genes with similar early measurements."""
import io
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge


def measurement_features(early, predictions):
    finite = np.isfinite(early)
    if not finite.any(1).all() or predictions.shape != (len(early), 3):
        raise ValueError('Require measured early fractions and the three original base forecasts')
    median = np.nanmedian(early, axis=1)
    mad = np.nanmedian(np.abs(early - median[:, None]), axis=1)
    # Public-predictor disagreement is also available to the matched no-kinetic fit.
    return np.column_stack([median, finite.mean(1), mad, np.abs(predictions[:, 1] - predictions[:, 2])])


def calibration_percentiles(calibration, points):
    columns = []
    for reference, query in zip(calibration.T, points.T, strict=True):
        ordered = np.sort(reference)
        columns.append((np.searchsorted(ordered, query, side='left') + np.searchsorted(ordered, query, side='right'))
                       / (2 * len(ordered)))
    return np.column_stack(columns)


def choices(k):
    if k == 2:
        return np.array([[a, 20-a] for a in range(21)]) / 20.
    if k == 3:
        return np.array([[a, b, 20-a-b] for a in range(21) for b in range(21-a)]) / 20.
    raise ValueError('The qualified field has two public forecasts and one optional kinetic forecast')


def conditional_blend(x, target, oof, query_x, query_predictions):
    if len(x) != len(target) or len(target) != len(oof) or oof.shape[1] != query_predictions.shape[1]:
        raise ValueError('Mismatched calibration or prediction axis')
    grid = choices(oof.shape[1])
    loss = np.abs(oof @ grid.T - target[:, None])
    calibration = calibration_percentiles(x, x)
    query = calibration_percentiles(x, query_x)
    # Fifty equivalent global calibration genes anchor local estimates in sparse regions.
    prior = 50 * loss.mean(0)
    penalty = np.square(grid - 1/oof.shape[1]).sum(1)
    selected = []
    for start in range(0, len(query), 64):
        distance = np.square(query[start:start+64, None, :] - calibration).sum(2)
        kernel = np.exp(-distance / (2 * .25**2))
        effective = 50 + kernel.sum(1, keepdims=True)
        risk = (kernel @ loss + prior) / effective + .003 * np.sqrt(50 / effective) * penalty
        selected.extend(grid[np.argmin(risk, axis=1)])
    weights = np.asarray(selected)
    return (weights * query_predictions).sum(1), weights


def issue(packet):
    with np.load(packet) as b:
        early, receiving = b['early_cal'], b['early_query']
        oof, pred, target = b['oof'], b['prediction'], b['cal_target']
        if not np.isfinite(np.r_[oof.ravel(), pred.ravel(), target]).all():
            raise ValueError('Incomplete original out-of-fold or receiving forecasts')
    x, q = measurement_features(early, oof), measurement_features(receiving, pred)
    train = np.column_stack([oof, calibration_percentiles(x, x)])
    test = np.column_stack([pred, calibration_percentiles(x, q)])
    forecast, weights = conditional_blend(x, target, oof, q, pred)
    ablated, public_weights = conditional_blend(x, target, oof[:, 1:], q, pred[:, 1:])
    models = {
        'ridge': Ridge(alpha=10),
        'extra_trees': ExtraTreesRegressor(n_estimators=128, min_samples_leaf=8, max_features=.8, random_state=42, n_jobs=1),
        'boost': HistGradientBoostingRegressor(loss='absolute_error', max_iter=100, max_leaf_nodes=15,
                                              min_samples_leaf=20, l2_regularization=1., random_state=42),
    }
    fields = {'conditional_kinetic': forecast, 'matched_public_only': ablated, 'equal_three': pred.mean(1)}
    # Applying the global rule also binds these released OOF values to the original F27 nominee.
    for label, inputs, outputs in [('global_three', oof, pred), ('global_public_only', oof[:, 1:], pred[:, 1:])]:
        grid = choices(inputs.shape[1])
        risk = np.abs(inputs @ grid.T-target[:, None]).mean(0)
        risk += .003*np.sqrt(50/len(target))*np.square(grid-1/inputs.shape[1]).sum(1)
        fields[label] = outputs @ grid[np.argmin(risk)]
    for label, model in models.items():
        fields[label] = np.clip(model.fit(train, target).predict(test), 0, 1)
    return dict(names=np.array(list(fields)), values=np.column_stack(list(fields.values())),
                weights=weights, matched_public_weights=public_weights)


if __name__ == '__main__':
    output = io.BytesIO()
    np.savez_compressed(output, **issue(io.BytesIO(sys.stdin.buffer.read())))
    sys.stdout.buffer.write(output.getvalue())
