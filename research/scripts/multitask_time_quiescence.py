"""Measure transfer from daughter-cell trajectories to post-stimulation trajectories."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from multitask_time_predict import apply_change, comparisons, read_pilots
from multitask_time_score import score_panel
from multitask_time_source import measurements
from vhcell.landmark_transfer import LandmarkTransfer


def corrected(query_predictions, calibration_predictions, calibration_outcomes):
    """Use a separate local median error for each forecast age."""
    if np.any(np.isfinite(calibration_outcomes).sum(axis=0) == 0):
        raise ValueError('One forecast time has no calibration measurement')
    return query_predictions + np.nanmedian(calibration_outcomes - calibration_predictions, axis=0)


def extract(workbook, folder):
    from openpyxl import load_workbook
    from review_paul_cdk2_activity import BLOCKS, SHEET, SOURCE_SHA

    if hashlib.sha256(workbook.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError('Unexpected Paul source workbook')
    book = load_workbook(workbook, read_only=True, data_only=True)
    try:
        table = list(book[SHEET].values)
    finally:
        book.close()
    if table[9][0] != 'Time since treatment (hrs)' or not np.allclose(table[9][1:117], np.arange(116) / 5):
        raise ValueError('Paul clock origin or cadence changed')
    pilots, reference, withheld = [], [], []
    for arm, (title, first) in BLOCKS.items():
        rows = table[first - 1:first + 199]
        if table[title - 1][0] != arm or [r[0] for r in rows] != list(range(1, 201)):
            raise ValueError('Invalid Paul arm or cell index')
        early = [(f'{arm}/{r[0]}', measurements(np.array(r[1:117], float), 5)) for r in rows]
        early = [(k, v) for k, v in early if np.isfinite(v[:3]).all()]
        early.sort(key=lambda item: hashlib.sha256(item[0].encode()).digest())
        for i, (k, v) in enumerate(early):
            pilots.append((k, arm, v[:3]))
            (reference if i < 12 else withheld).append((k, arm, v[3:]))
    for filename, records, column in [('paul_pilots', pilots, 'x'), ('paul_reference', reference, 'y'),
                                       ('paul_outcomes', withheld, 'y')]:
        ids, groups, values = zip(*records)
        np.savez_compressed(folder / f'{filename}.npz', ids=ids, groups=groups, **{column: values})


def local_controls(x, q, y):
    outputs = {}
    for j in range(3):
        valid = np.isfinite(y[:, j])
        for name, a, b in [('current', x[:, -1:], q[:, -1:]), ('all', x, q)]:
            center = a[valid].mean(axis=0)
            scale = np.maximum(a[valid].std(axis=0), 1e-8)
            a, b = (a[valid] - center) / scale, (b - center) / scale
            ridge = Ridge(alpha=4).fit(a, y[valid, j])
            outputs.setdefault('local_ridge_' + name, []).append(ridge.predict(b))
            distance = np.sum((b[:, None, :] - a[None, :, :]) ** 2, axis=2)
            near = np.argsort(distance, axis=1, kind='stable')[:, :4]
            outputs.setdefault('local_neighbors_' + name, []).append(y[valid, j][near].mean(axis=1))
    return {k: np.column_stack(v) for k, v in outputs.items()}


def freeze(folder):
    ids, groups, x = read_pilots(folder, 'paul')
    _, _, train = read_pilots(folder, 'min')
    y = np.load(folder / 'min_outcomes.npz')['y']
    bank = comparisons(train, y, x)
    selection = json.loads((folder / 'forecast_seal.json').read_text())['source_selected_for_9_12_15h']
    bank['source_selected'] = np.column_stack([bank[v][:, i] for i, v in enumerate(selection)])
    bank['shared_landmark'] = LandmarkTransfer.load(folder / 'cdk2_levels.npz').predict(x)
    bank['shared_change'] = apply_change(LandmarkTransfer.load(folder / 'cdk2_change.npz'), x)
    historical = sorted(bank)
    aux = np.load(folder / 'paul_reference.npz')
    calibration = np.isin(ids, aux['ids'])
    if len(set(aux['ids'])) != len(aux['ids']) or not np.array_equal(ids[calibration], aux['ids']):
        raise ValueError('Paul calibration IDs differ')
    predictions, selected_ids, selected_arms, last_values = {}, [], [], []
    for arm in np.unique(groups):
        fit, query = (groups == arm) & calibration, (groups == arm) & ~calibration
        local_y = aux['y'][aux['groups'] == arm]
        chosen = {k: v[query] for k, v in bank.items()}
        for name, values in bank.items():
            chosen['corr_' + name] = corrected(values[query], values[fit], local_y)
        chosen['local_median'] = np.broadcast_to(np.nanmedian(local_y, axis=0), (query.sum(), 3))
        chosen.update(local_controls(x[fit], x[query], local_y))
        chosen['calibrated_blend'] = 0.5 * (chosen['corr_shared_landmark'] + chosen['corr_persistence'])
        for name, predictions_for_arm in chosen.items():
            predictions.setdefault(name, []).append(predictions_for_arm)
        selected_ids.extend(ids[query])
        selected_arms.extend(groups[query])
        last_values.extend(x[query, -1])
    path = folder / 'paul_forecasts.npz'
    names = sorted(predictions)
    np.savez_compressed(path, forecasts=np.stack([np.vstack(predictions[k]) for k in names]), methods=names,
                        historical=historical, ids=selected_ids, groups=selected_arms, current=last_values)
    (folder / 'paul_seal.json').write_text(json.dumps({'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                                      'calibration_ids': aux['ids'].tolist()}, indent=2) + '\n')


def score(folder, output):
    seal = json.loads((folder / 'paul_seal.json').read_text())
    path = folder / 'paul_forecasts.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest() != seal['sha256']:
        raise ValueError('Paul predictions differ from seal')
    obs, pred = np.load(folder / 'paul_outcomes.npz'), np.load(path)
    by_id = dict(zip(obs['ids'], obs['y']))
    if set(by_id) != set(pred['ids']) or set(by_id) & set(seal['calibration_ids']):
        raise ValueError('Outcome identities overlap calibration or differ from the frozen forecasts')
    y = np.array([by_id[k] for k in pred['ids']])
    panels = {}
    for arm in np.unique(pred['groups']):
        take = pred['groups'] == arm
        panels[arm] = {}
        for budget in ('source_only', 'twelve_reference'):
            keep = np.isin(pred['methods'], pred['historical']) if budget == 'source_only' else np.ones(len(pred['methods']), bool)
            names = list(pred['methods'][keep])
            extras = {} if budget == 'source_only' else {
                'candidates': ('calibrated_blend',),
                'references': ('shared_landmark', 'corr_persistence', 'local_median', 'persistence'),
            }
            panels[arm][budget] = score_panel(names, pred['forecasts'][keep][:, take], y[take],
                                              pred['current'][take], np.random.default_rng(8153), **extras)
    output.write_text(json.dumps({'seal': seal, 'panels': panels}, allow_nan=False, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['extract', 'freeze', 'score'])
    parser.add_argument('folder', type=Path)
    parser.add_argument('--workbook', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.stage == 'extract':
        extract(args.workbook, args.folder)
    elif args.stage == 'freeze':
        freeze(args.folder)
    else:
        score(args.folder, args.output)
