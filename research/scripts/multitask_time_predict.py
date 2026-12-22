"""Freeze CDK2 trajectory forecasts using historical labeled cells and three early medians."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from vhcell.landmark_transfer import LandmarkTransfer, fit_landmark_transfer


def fit_change(pilots, outcomes, groups):
    return fit_landmark_transfer(np.diff(pilots), outcomes - pilots[:, -1:], groups)


def apply_change(model, pilots):
    return pilots[:, -1:] + model.predict(np.diff(pilots))


def calibration_offsets(model, pilots, outcomes):
    """Estimate the two additive corrections using separate receiving reference cells."""
    pilots, outcomes = np.asarray(pilots, float), np.asarray(outcomes, float)
    if (pilots.ndim != 2 or pilots.shape != outcomes.shape or pilots.shape[1] != 3
            or not len(pilots) or not np.isfinite(pilots).all() or np.isinf(outcomes).any()
            or np.any(np.isfinite(outcomes).sum(axis=0) == 0)):
        raise ValueError('Provide aligned n × 3 pilots and outcomes with an observed reference at each horizon')
    return {'historical_offset': np.nanmedian(outcomes - model.predict(pilots), axis=0).tolist(),
            'persistence_offset': np.nanmedian(outcomes - pilots[:, -1:], axis=0).tolist(),
            'reference_cells_per_age': np.isfinite(outcomes).sum(axis=0).tolist()}


def apply_calibration(model, pilots, offsets):
    historical = model.predict(pilots) + np.asarray(offsets['historical_offset'])
    persistence = pilots[:, -1:] + np.asarray(offsets['persistence_offset'])
    return 0.5 * (historical + persistence)


def comparisons(pilots, outcomes, query):
    """Fit matched-budget controls. CDK2-specific predictions use equal clock spacing."""
    from scipy.spatial.distance import cdist, pdist
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge

    latest = query[:, -1:]
    elapsed = np.array([3, 6, 9])
    drift = (latest - query[:, :1]) / 4
    comparisons = {
        'persistence': np.tile(latest, (1, 3)),
        'trend': latest + drift * elapsed,
        'half_trend': latest + 0.5 * drift * elapsed,
        'historical_median': np.broadcast_to(np.median(outcomes, axis=0), (len(query), 3)),
        'median_change': latest + np.median(outcomes - pilots[:, -1:], axis=0),
    }
    for label, inputs, queries, targets, anchor in (
        ('current', pilots[:, -1:], latest, outcomes, 0),
        ('levels', pilots, query, outcomes, 0),
        ('change', np.diff(pilots), np.diff(query), outcomes - pilots[:, -1:], latest),
    ):
        mean, sd = inputs.mean(axis=0), np.maximum(inputs.std(axis=0), 1e-8)
        x, q = (inputs - mean) / sd, (queries - mean) / sd
        for penalty in (1, 20):
            ridge = Ridge(alpha=penalty).fit(x, targets)
            comparisons[f'{label}_ridge{penalty}'] = anchor + ridge.predict(q)
        d = cdist(q, x, 'sqeuclidean')
        nearest = np.argsort(d, axis=1, kind='stable')
        for neighbors in (8, 24, 64):
            comparisons[f'{label}_neighbors{neighbors}'] = anchor + targets[nearest[:, :neighbors]].mean(axis=1)
        bandwidth = max(np.median(pdist(x, metric='sqeuclidean')), 1e-6)
        center = targets.mean(axis=0)
        kernel = np.exp(-cdist(x, x, 'sqeuclidean') / (2 * bandwidth))
        smooth = np.exp(-d / (2 * bandwidth))
        for penalty in (0.25, 4):
            coefficients = np.linalg.solve(kernel + penalty * np.eye(len(x)), targets - center)
            comparisons[f'{label}_kernel{penalty}'] = anchor + center + smooth @ coefficients
        forest = ExtraTreesRegressor(n_estimators=96, min_samples_leaf=6, max_features=1.0,
                                      random_state=6143, n_jobs=1).fit(x, targets)
        comparisons[f'{label}_trees'] = anchor + forest.predict(q)
    return comparisons


def read_pilots(directory, panel):
    with np.load(directory / f'{panel}_pilots.npz') as inputs:
        return inputs['ids'], inputs['groups'], inputs['x']


def freeze(directory, output):
    ids, groups, x = read_pilots(directory, 'min')
    with np.load(directory / 'min_outcomes.npz') as historical:
        if not np.array_equal(ids, historical['ids']) or not np.array_equal(groups, historical['groups']):
            raise ValueError('Historical identities differ')
        y = historical['y']
    folds = []
    for well in np.unique(groups):
        held = groups == well
        controls = comparisons(x[~held], y[~held], x[held])
        folds.append({k: np.abs(v - y[held]).mean(axis=0) for k, v in controls.items()})
    methods = sorted(folds[0])
    errors = np.array([[f[k] for k in methods] for f in folds]).mean(axis=0)
    selected = [methods[i] for i in np.argmin(errors, axis=0)]
    levels = fit_landmark_transfer(x, y, groups)
    changed = fit_change(x, y, groups)
    output.mkdir(parents=True, exist_ok=True)
    levels.save(output / 'cdk2_levels.npz')
    changed.save(output / 'cdk2_change.npz')
    checksums = {}
    for panel in ('cornwell', 'mammary', 'retinal'):
        receiving_ids, receiving_groups, q = read_pilots(directory, panel)
        predictions = comparisons(x, y, q)
        predictions['source_selected'] = np.column_stack([predictions[m][:, j] for j, m in enumerate(selected)])
        predictions['shared_landmark'] = levels.predict(q)
        predictions['shared_change'] = apply_change(changed, q)
        names = sorted(predictions)
        dest = output / f'{panel}_forecasts.npz'
        np.savez_compressed(dest, ids=receiving_ids, groups=receiving_groups, methods=names,
                            forecasts=np.stack([predictions[k] for k in names]), current=q[:, -1])
        checksums[dest.name] = hashlib.sha256(dest.read_bytes()).hexdigest()
    (output / 'forecast_seal.json').write_text(json.dumps({
        'historical_cells': len(ids), 'wells': sorted(set(groups)), 'source_selected_for_9_12_15h': selected,
        'forecasts_sha256': checksums,
    }, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('freeze')
    run.add_argument('inputs', type=Path)
    run.add_argument('output', type=Path)
    calibrate = sub.add_parser('calibrate')
    calibrate.add_argument('level_weights', type=Path)
    calibrate.add_argument('references', type=Path, help='NPZ with n × 3 arrays x and y')
    calibrate.add_argument('output', type=Path)
    predict = sub.add_parser('predict')
    predict.add_argument('weights', type=Path)
    use = predict.add_mutually_exclusive_group()
    use.add_argument('--calibration', type=Path, help='Apply the two receiving-study offsets to level weights')
    use.add_argument('--change', action='store_true', help='Use with the offset-invariant change weights')
    predict.add_argument('pilots', nargs=3, type=float, metavar='CDK2')
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze(args.inputs, args.output)
    elif args.command == 'calibrate':
        with np.load(args.references) as references:
            offsets = calibration_offsets(LandmarkTransfer.load(args.level_weights), references['x'], references['y'])
        args.output.write_text(json.dumps(offsets, indent=2) + '\n')
    else:
        model = LandmarkTransfer.load(args.weights)
        inputs = np.array([args.pilots])
        if args.calibration:
            values = apply_calibration(model, inputs, json.loads(args.calibration.read_text()))[0]
        else:
            values = (apply_change(model, inputs) if args.change else model.predict(inputs))[0]
        print(json.dumps(dict(zip(('age_9h', 'age_12h', 'age_15h'), values))))
