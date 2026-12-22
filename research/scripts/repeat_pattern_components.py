"""Decompose the joint Brier gain and describe exact six-bit predictions after replay."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import repeat_pattern_issue as issue
from scripts.repeat_panel_holdout import digest
from scripts.repeat_pattern_evaluate import outcome
from scripts.repeat_pattern_target import BITS, product
from scripts.repeat_short_packets import signed, stage
from scripts.repeat_sparse_keys import TARGETS


METHODS = ('pattern', 'recombined', 'direct_pattern', 'local_empirical')
# Column s is the parity of the subset encoded by s. Columns have norm eight.
PARITY = 1 - 2 * ((BITS @ BITS.T) % 2)
ORDERS = BITS.sum(1)


def errors(law, codes):
    """Mean squared error along each orthonormal axis of the 64-class outcome."""
    return np.square(law @ PARITY - PARITY[codes]).mean(0) / 64


def participant(forecasts, codes):
    joint, independent = forecasts['pattern'], forecasts['recombined']
    expected = product((joint @ BITS).clip(0, 1))
    if not np.allclose(independent, expected, rtol=0., atol=1e-12):
        raise ValueError('Different independent product')
    gain = errors(independent, codes) - errors(joint, codes)
    if np.max(np.abs(gain[ORDERS <= 1])) > 1e-12:
        raise ValueError('Changed single-marker contributions')
    row = {'total': float(gain.sum())}
    for size in range(1, 7):
        row[f'order_{size}'] = float(gain[ORDERS == size].sum())
    for k in np.flatnonzero(ORDERS == 2):
        names = [name for name, flag in zip(TARGETS, BITS[k]) if flag]
        row['pair_' + '_'.join(names)] = float(gain[k])
    for key in METHODS:
        law = forecasts[key]
        row['accuracy_' + key] = float(np.mean(law.argmax(1) == codes))
        row['confidence_' + key] = float(law.max(1).mean())
        if key != 'pattern':
            row['accuracy_gain_' + key] = row['accuracy_pattern'] - row['accuracy_' + key]
    return row


def intervals(rows):
    if len(rows) < 2 or any(row.keys() != rows[0].keys() for row in rows):
        raise ValueError('Different participant summaries')
    n = len(rows)
    weights = np.random.default_rng(221).multinomial(n, [1/n]*n, 65536) / n
    matrix = np.array([[row[k] for k in rows[0]] for row in rows])
    bounds = np.quantile(weights @ matrix, [.0125, .9875], axis=0)
    return {k: dict(mean=float(matrix[:, j].mean()), interval97_5=bounds[:, j].tolist())
            for j, k in enumerate(rows[0])}


def run(root, parent):
    score_sha = digest(root / 'scores.json.gz')
    audit = json.loads((root / 'replay.json').read_bytes())
    if audit['protocol'] != 221 or audit['score_sha256'] != score_sha:
        raise ValueError('Different replay record')
    with gzip.open(root / 'scores.json.gz') as stream:
        report = json.load(stream)
    initial = stage(root, 'issued')
    inputs, targets = stage(parent, 'inputs'), stage(parent, 'targets')
    if (report['protocol'] != 221 or report['nominee'] != 'pattern'
            or set(report['sites']) != set(issue.SITES)
            or report['released'] != json.loads(signed(parent, 'authorized.json', targets).read_bytes())['utc']):
        raise ValueError('Different study')
    sites = {}
    for site, study in report['sites'].items():
        rows = []
        for key in study['donors']:
            name = key + '.npz'
            source = signed(parent, 'full/calibration/' + name, inputs)
            sample = issue.calibration(source)
            law = issue.read(signed(root, 'initial/' + name, initial), sample, digest(source))
            codes = outcome(signed(parent, 'full/outcomes/' + name, targets), sample)
            rows.append(participant(dict(zip(issue.INITIAL, law, strict=True)), codes))
        # Verify the direction, scale and participant order against the original score.
        if not np.allclose([r['total'] for r in rows], study['recombined']['donor_gains_vs_point_rival'],
                           atol=2e-11, rtol=0.):
            raise ValueError('Decomposition disagrees with the replayed Brier gains')
        sites[site] = dict(donors=study['donors'], rows=rows, summary=intervals(rows))
    return dict(supplementary=True, protocol=221, score_sha256=score_sha, draws=65536, seed=221,
                units='Absolute Brier gain vs recombined. Accuracy and confidence are fractions.', sites=sites)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'parent', 'output'):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    payload = json.dumps(run(args.root, args.parent), indent=2, allow_nan=False)
    with args.output.open('x') as out:
        out.write(payload + '\n')
