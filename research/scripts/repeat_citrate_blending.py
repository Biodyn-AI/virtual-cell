"""Fit one donor-weighted reliability coefficient for a precursor-based label profile."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.repeat_citrate_condensation import donor_scores, normalized
from scripts.repeat_citrate_diagnostics import FOLLOWUP
from scripts.repeat_citrate_score import compare, checksum


def adjust(features, target, profiles, donors, held):
    """Conditional shape ridge with one [0,1] coefficient per historical model.

    Fit each model separately. Solve the ordinary feature coefficients as a
    linear function of that coefficient. The remaining objective is quadratic.
    Equal donor weights sum to one, so ridge penalty 2 is sample-size stable.
    """
    train = ~held
    _, indices, counts = np.unique(donors[train], return_inverse=True, return_counts=True)
    weights = 1. / (counts[indices] * len(counts))
    center = weights @ features[train]
    scale = np.sqrt(weights @ ((features[train] - center) ** 2))
    scaled = (features - center) / np.where(scale > 1e-12, scale, 1)
    design = scaled[train]
    gram = design.T @ (design * weights[:, None])
    operator = np.linalg.solve(gram + 2 * np.eye(len(gram)), design.T * weights)
    # The intercept is unpenalized. H maps training values to full fitted values.
    smoother = weights[None, :] + scaled @ operator
    p = profiles[train]
    y = target[train]
    predicted_y = smoother @ y
    predicted_p = (smoother @ p.reshape(len(p), -1)).reshape(profiles.shape)
    numerator = np.einsum('i,ijk,ik->j', weights, p, y - predicted_y[train])
    denominator = np.einsum('i,ijk,ijk->j', weights, p, p - predicted_p[train])
    beta = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-14)
    beta = np.clip(beta, 0., 1.)
    forecast = predicted_y[held, None, :] + beta[None, :, None] * (
        profiles[held] - predicted_p[held])
    forecast = np.maximum(0., forecast)
    return forecast / forecast.sum(axis=2, keepdims=True), beta


def run(root, site, archive):
    path = root / f'{site}_issued.npz'
    assert checksum(path) == json.loads((root / 'issued.json').read_text())[site]['sha256']
    with np.load(path) as bank, np.load(root / f'{site}_inputs.npz') as inputs, \
            np.load(archive / f'{site}_calibrated.npz') as previous:
        with np.load(root / f'{site}_observed.npz') as obs:
            np.testing.assert_equal(bank['ids'], obs['ids'])
            rows = np.isfinite(obs['truth']).all(axis=1)
            np.testing.assert_equal(previous['truth'], obs['truth'][rows])
        np.testing.assert_equal(previous['donors'], bank['donors'][rows])
        np.testing.assert_equal(inputs['ids'], bank['ids'])
        y, donors = previous['truth'], previous['donors']
        x = inputs['x'][rows]
        np.testing.assert_equal(x[:, 9], y[:, 0])
        singles = bank['methods'].tolist()
        profiles = bank['singles'][rows, :, 1:]
        historical, labels = previous['donor_errors'], previous['labels'].tolist()
    if np.any(y[:, 0] >= 1):
        raise ValueError('This sensitivity requires positive labeled mass')
    features = np.column_stack([x, normalized(x[:, 1:4]), normalized(x[:, 5:9])])
    profiles = profiles / (1 - x[:, 9, None, None])
    # A constant historical profile reduces algebraically to an unanchored ridge.
    profiles = np.concatenate([profiles, np.full((len(x), 1, 6), 1 / 6)], axis=1)
    singles.append('no_anchor')
    estimates = np.empty_like(profiles)
    coefficients = []
    for donor in np.unique(donors):
        held = donors == donor
        estimates[held], w = adjust(features, normalized(y[:, 1:]), profiles, donors, held)
        coefficients.append(w)
    estimates *= 1 - x[:, 9, None, None]
    losses = donor_scores(.5 * np.abs(y[:, None, 1:] - estimates).sum(axis=2), donors)
    combined = np.column_stack([losses, historical])
    names = ['reliability/' + name for name in singles] + labels
    chosen = singles.index(FOLLOWUP)
    n = len(combined)
    draws = np.random.default_rng(20261214).multinomial(n, np.full(n, 1 / n), size=8192)
    tests = {'all': range(len(names)),
             'without_anchor': [singles.index('no_anchor')],
             'vs_calibrated': [names.index('calibrated/' + FOLLOWUP)],
             'vs_source': [names.index(FOLLOWUP)]}
    report = dict(donors=n, specimens=len(y), mean_tv=dict(zip(names, combined.mean(axis=0))),
                  beta_range=np.quantile(np.stack(coefficients)[:, chosen], [0, .5, 1]).tolist())
    for key, group in tests.items():
        ids = [chosen] + [j for j in group if j != chosen]
        report[key] = compare(combined[:, ids], [names[j] for j in ids], 0, draws)
    np.savez_compressed(archive / f'{site}_reliability.npz', donors=donors, estimates=estimates,
                        names=singles, coefficients=coefficients, losses=losses)
    print(site, report['beta_range'], report['all']['rank'], report['all']['mae_tv'],
          report['all']['best_rival'], report['all']['relative_gain'], flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clinical_directory', type=Path)
    parser.add_argument('kidney_directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = {}
    for site in ('Kidney', 'Michigan', 'Texas'):
        source = args.kidney_directory if site == 'Kidney' else args.clinical_directory
        report[site] = run(source, site, args.kidney_directory)
    args.output.write_bytes(gzip.compress((json.dumps(report, allow_nan=False) + '\n').encode(), mtime=0))
