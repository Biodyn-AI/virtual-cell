"""Recompute all main point estimates and refire the two saved models on held inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from multitask_time_predict import apply_calibration, apply_change, read_pilots
from vhcell.landmark_transfer import LandmarkTransfer


def verify(folder):
    saved = json.loads((folder / 'multitask_time_scores.json').read_text())
    levels = LandmarkTransfer.load(folder / 'cdk2_levels.npz')
    shifts = LandmarkTransfer.load(folder / 'cdk2_change.npz')
    max_model_error = max_mae_error = 0.0
    values = means = 0
    for study in ('cornwell', 'retinal', 'mammary'):
        ids, groups, x = read_pilots(folder, study)
        with np.load(folder / f'{study}_outcomes.npz') as labels, np.load(folder / f'{study}_forecasts.npz') as bundle:
            assert np.array_equal(ids, labels['ids']) and np.array_equal(ids, bundle['ids'])
            assert np.array_equal(groups, labels['groups']) and np.array_equal(groups, bundle['groups'])
            y, methods, forecasts = labels['y'], list(bundle['methods']), bundle['forecasts']
        for method, reproduced in [('shared_landmark', levels.predict(x)), ('shared_change', apply_change(shifts, x))]:
            max_model_error = max(max_model_error, float(np.max(np.abs(forecasts[methods.index(method)] - reproduced))))
            values += reproduced.size
        for group in (np.unique(groups) if study == 'cornwell' else [None]):
            usable = np.isfinite(y).all(axis=1)
            key = study
            if group is not None:
                key += '_' + group
                usable &= groups == group
            for i, method in enumerate(methods):
                expected = saved['panels'][key]['methods'][method]['mae']
                actual = np.abs(y[usable] - forecasts[i, usable]).mean()
                max_mae_error = max(max_mae_error, abs(expected - actual))
                means += 1
    paul = json.loads((folder / 'multitask_time_quiescence_scores.json').read_text())
    paul_ids, _, paul_x = read_pilots(folder, 'paul')
    by_input_id = dict(zip(paul_ids, paul_x))
    calibrated_count, max_calibrated_error = 0, 0.0
    with np.load(folder / 'paul_forecasts.npz') as pred, np.load(folder / 'paul_outcomes.npz') as obs:
        by_id = dict(zip(obs['ids'], obs['y']))
        assert not set(by_id) & set(paul['seal']['calibration_ids'])
        y = np.array([by_id[k] for k in pred['ids']])
        for arm, budgets in paul['panels'].items():
            arm_rows = pred['groups'] == arm
            inputs = np.array([by_input_id[k] for k in pred['ids'][arm_rows]])
            offsets = json.loads((folder / f'paul_{arm}_offsets.json').read_text())
            actual_blend = apply_calibration(levels, inputs, offsets)
            held_blend = pred['forecasts'][list(pred['methods']).index('calibrated_blend'), arm_rows]
            max_calibrated_error = max(max_calibrated_error, float(np.max(np.abs(actual_blend - held_blend))))
            calibrated_count += actual_blend.size
            eligible = arm_rows & np.isfinite(y).all(axis=1)
            for summary in budgets.values():
                for name, stats in summary['methods'].items():
                    i = list(pred['methods']).index(name)
                    actual = np.abs(y[eligible] - pred['forecasts'][i, eligible]).mean()
                    max_mae_error = max(max_mae_error, abs(stats['mae'] - actual))
                    means += 1
    if max(max_mae_error, max_model_error, max_calibrated_error) > 1e-10:
        raise ValueError(f'Forecast or summary replay failed: {max_model_error}, {max_mae_error}')
    return {'reproduced_forecasts': values, 'recomputed_means': means, 'maximum_forecast_difference': max_model_error,
            'maximum_score_difference': max_mae_error, 'calibrated_values': calibrated_count,
            'maximum_calibrated_difference': max_calibrated_error,
            'score_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in sorted(folder.glob('multitask_time*score*.json'))}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder), indent=2))
