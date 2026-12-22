"""Retrospective fixed-bank sensitivity analyses for the two citrate assays."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.repeat_citrate_benchmark import NOMINATED, SITES
from scripts.repeat_citrate_condensation import donor_scores
from scripts.repeat_citrate_score import compare, checksum

FOLLOWUP = 'condensation/2/0.75/1'
SERIAL_ALPHA = .05 / (203 * 204)


def upper_bootstrap_bound(values, tail):
    """Chernoff upper bound for a mean of n draws from n observed donor rows.

    Shift each column to have maximum zero, so all exponentials are <= 1.
    For any tilt t>0 the log moment bound divided by t is valid, including
    the smallest over a deterministic grid. Never exceed the support.
    """
    peak = values.max(axis=0)
    span = np.maximum(np.ptp(values, axis=0), 1e-14)
    scaled = (values - peak) / span
    bound = np.zeros_like(peak, dtype=float)
    for tilt in np.geomspace(.01, 1000., 64):
        log_moment = np.log(np.exp(tilt * scaled).mean(axis=0))
        bound = np.minimum(bound, (log_moment - np.log(tail) / len(values)) / tilt)
    return peak + bound * span


def serial_bounds(differences, alpha):
    """Enclose the reselected *bootstrap* gain, conditional on observed donors.

    The lower tail allows any competitor to become best. For the upper tail
    the minimum cannot exceed the gain versus the original strongest rival.
    """
    best = differences.mean(axis=0).argmin()
    lower = -upper_bootstrap_bound(-differences, alpha / (2 * differences.shape[1]))
    upper = upper_bootstrap_bound(differences[:, best:best + 1], alpha / 2)
    return [float(lower.min()), float(upper[0])]


def candidate_panel(errors, names, candidate, rivals, draws):
    chosen = names.index(candidate)
    subset = [chosen] + [j for j in rivals if j != chosen]
    loss = errors[:, subset]
    methods = [names[i] for i in subset]
    summary = compare(loss, methods, 0, draws)
    gains = loss[:, 1:] - loss[:, :1]
    winner = gains.mean(axis=0).argmin()
    summary.update(
        serial_203_bootstrap_enclosure=serial_bounds(gains, SERIAL_ALPHA),
        donors_won=int((gains[:, winner] > 0).sum()),
        donors_tied=int((gains[:, winner] == 0).sum()),
        one_donor_omitted_gain_range=[
            float(reduce(((gains.sum(axis=0) - gains) / (len(gains) - 1)).min(axis=1)))
            for reduce in (np.min, np.max)
        ],
    )
    return summary


def evaluate(root, site, base):
    path = root / f'{site}_issued.npz'
    if checksum(path) != base['issued'][site]['sha256']:
        raise ValueError('Forecast file changed')
    with np.load(path) as bank, np.load(root / f'{site}_observed.npz') as observed:
        np.testing.assert_equal(bank['ids'], observed['ids'])
        truth = observed['truth']
        valid = np.isfinite(truth).all(axis=1)
        predictions = np.concatenate([bank['singles'], bank['blends']], axis=1)
        loss = .5 * np.abs(predictions[valid] - truth[valid, None, :]).sum(axis=2)
        errors = donor_scores(loss, bank['donors'][valid])
        names = bank['methods'].tolist()
        n_single = len(names)
        names += [names[i] + ' + ' + names[j] for i, j in bank['pairs']]
    panel = base['sites'][site]['all']
    np.testing.assert_allclose(errors.mean(axis=0), [panel['mean_tv'][k] for k in names])
    n = len(errors)
    draws = np.random.default_rng(20261214).multinomial(n, np.full(n, 1 / n), size=8192)
    sets = {
        'singles': range(n_single),
        'with_pairs': range(len(names)),
        'outside_grid': [i for i in range(n_single) if not names[i].startswith('condensation/')],
        'pretrained': [i for i in range(n_single)
                       if names[i].startswith(('TabDPT/', 'kumo_large/', 'tabicl/'))],
    }
    return {
        candidate: {key: candidate_panel(errors, names, candidate, indices, draws)
                    for key, indices in sets.items()}
        for candidate in (NOMINATED, FOLLOWUP)
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('scores', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    report = json.loads(gzip.decompress(args.scores.read_bytes()))
    diagnostics = dict(
        serial_alpha=SERIAL_ALPHA,
        note='Retrospective. The serial enclosure bounds the conditional bootstrap law only.',
        primary=NOMINATED, selected_after_scoring=FOLLOWUP,
        sites={site: evaluate(args.directory, site, report) for site in SITES},
    )
    args.out.write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + '\n')
