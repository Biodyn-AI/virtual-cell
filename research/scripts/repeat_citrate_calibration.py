"""Exploratory within-site calibration after clinical transfer, withholding whole donors."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.repeat_citrate_benchmark import estimators, fixed_zero
from scripts.repeat_citrate_condensation import donor_scores, normalized
from scripts.repeat_citrate_diagnostics import FOLLOWUP
from scripts.repeat_citrate_score import compare, checksum


def correct_by_donor(forecasts, truth, donors):
    """Recenter the labeled profile using only other donors at the same site."""
    m0 = truth[:, :1]
    mass = 1 - m0
    valid = mass.ravel() > 0
    source = forecasts[:, :, 1:]
    shape = np.divide(source, mass[:, :, None], out=np.zeros_like(source), where=mass[:, :, None] > 0)
    target = truth[valid, 1:] / mass[valid]
    residual = target[:, None, :] - shape[valid]
    donor_residual = donor_scores(residual, donors[valid])
    groups = np.unique(donors[valid])
    if len(groups) < 2:
        raise ValueError('Need at least two donors with measurable labeling')
    offset = np.empty_like(shape)
    for key in np.unique(donors):
        offset[donors == key] = donor_residual[groups != key].mean(axis=0)
    adjusted = np.maximum(0., shape + offset)
    adjusted /= np.maximum(1e-14, adjusted.sum(axis=2, keepdims=True))
    out = forecasts.copy()
    out[:, :, 1:] = adjusted * mass[:, :, None]
    np.testing.assert_allclose(out.sum(axis=2), 1)
    return out


def local_models(x, y, donors, anchor):
    """Refit ordinary regressors with the same site's other complete donors."""
    features = np.column_stack([x, normalized(x[:, 1:4]), normalized(x[:, 5:9])])
    models = {}
    for group in np.unique(donors):
        train = donors != group
        test = ~train
        targets = {'absolute': y[train, 1:], 'relative': normalized(y[train, 1:]),
                   'residual': y[train, 1:] - anchor[train, 1:]}
        for label, target in targets.items():
            for name, estimator in estimators():
                pred = estimator.fit(features[train], target).predict(features[test])
                if label == 'residual':
                    pred += anchor[test, 1:]
                models.setdefault(f'local/{name}/{label}', np.zeros_like(y))[test] = fixed_zero(x[test], pred)
    return models


def evaluate(root, site, out):
    filename = root / f'{site}_issued.npz'
    assert checksum(filename) == json.loads((root / 'issued.json').read_text())[site]['sha256']
    with np.load(filename) as bank, np.load(root / f'{site}_observed.npz') as raw, \
            np.load(root / f'{site}_inputs.npz') as inputs:
        np.testing.assert_equal(bank['ids'], raw['ids'])
        np.testing.assert_equal(bank['ids'], inputs['ids'])
        valid = np.isfinite(raw['truth']).all(axis=1)
        truth, donors, x = raw['truth'][valid], bank['donors'][valid], inputs['x'][valid]
        singles = bank['methods'].tolist()
        names = singles + [singles[i] + ' + ' + singles[j] for i, j in bank['pairs']]
        original = np.concatenate([bank['singles'][valid], bank['blends'][valid]], axis=1)
    anchor = original[:, names.index(FOLLOWUP)]
    calibrated = correct_by_donor(original, truth, donors)
    learners = local_models(x, truth, donors, anchor)
    local = np.stack(list(learners.values()), axis=1)
    losses = [donor_scores(.5 * np.abs(forecast - truth[:, None, :]).sum(axis=2), donors)
              for forecast in (original, calibrated, local)]
    corrected = calibrated[:, names.index(FOLLOWUP)]
    n = len(losses[0])
    draws = np.random.default_rng(20261214).multinomial(n, np.full(n, 1 / n), size=8192)
    labels = names + ['calibrated/' + name for name in names] + list(learners)
    errors = np.concatenate(losses, axis=1)
    chosen = labels.index('calibrated/' + FOLLOWUP)
    pair = [chosen, names.index(FOLLOWUP)]
    improved = compare(errors[:, pair], [labels[j] for j in pair], 0, draws)
    overall = compare(errors, labels, chosen, draws)
    residual = donor_scores(anchor - truth, donors)
    np.savez_compressed(out / f'{site}_calibrated.npz', donors=donors, truth=truth, corrected=corrected,
                        individual=singles, calibrated=calibrated[:, :len(singles)], local=local,
                        learners=list(learners), labels=labels, donor_errors=errors)
    report = dict(donors=n, specimens=len(donors), source_bias=residual.mean(axis=0).tolist(),
                  corrected_bias=donor_scores(corrected - truth, donors).mean(axis=0).tolist(),
                  gain_over_original=improved, all_held=overall,
                  mean_tv=dict(zip(labels, errors.mean(axis=0))))
    print(site, improved, overall, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clinical_directory', type=Path)
    parser.add_argument('kidney_directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    summary = {}
    for site in ('Kidney', 'Michigan', 'Texas'):
        source = args.kidney_directory if site == 'Kidney' else args.clinical_directory
        summary[site] = evaluate(source, site, args.kidney_directory)
    args.output.write_bytes(gzip.compress((json.dumps(summary, allow_nan=False) + '\n').encode(), mtime=0))
