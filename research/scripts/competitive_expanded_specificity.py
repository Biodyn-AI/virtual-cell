"""Audit the held 149-target benchmark against zero and all possible incorrect pairings."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_expanded import partition
from competitive_pluripotent import row_correlations
from competitive_specificity import paired_excess


def score(scratch, out):
    reg = load(out / 'competitive_expanded_split.json')
    frozen = load(out / 'competitive_expanded_frozen.json.gz')
    baseline = load(out / 'competitive_expanded_scores.json.gz')
    names, truth = partition(scratch / 'test.npz', reg, frozen['test'])
    _, train = partition(scratch / 'development.npz', reg, frozen['development'])
    mask = np.zeros(len(reg['genes']), bool)
    mask[frozen['gene_indices']] = True
    mask &= ~np.isin(reg['genes'], reg['targets']) & np.isfinite(truth).all(axis=0)
    truth = truth[:, mask]
    mean = train[:, mask].mean(axis=0).astype(np.float32).astype(float)
    indices = [frozen['test'].index(n) for n in names]
    ledger = {'zero': np.zeros_like(truth)}
    for filename, sealed, keys in [
        (
            'expanded_bank.npz',
            frozen['bank_sha256'],
            dict(selected='selected', scaled_direct='direct_donor', shared_mean='mean'),
        ),
        (
            'liu_bank.npz',
            baseline['reference_frozen'],
            dict(liu_weighted='liu_weighted', liu_bilinear='liu_bilinear'),
        ),
    ]:
        filepath = scratch / filename
        if hashlib.sha256(filepath.read_bytes()).hexdigest() != sealed:
            raise ValueError('Bank changed')
        with np.load(filepath) as bank:
            for name, key in keys.items():
                ledger[name] = bank[key][indices][:, mask].astype(float)
    scores = {}
    rows = {}
    for key, pred in ledger.items():
        scores[key] = dict(
            development_mean_relative=float(row_correlations(truth - mean, pred - mean).mean()),
            mae=float(np.mean(abs(truth - pred))),
        )
        specific = paired_excess(truth - mean, pred - mean)
        rows[key] = specific
        scores[key]['pairing_advantage'] = float(specific.mean())
    rng = np.random.default_rng(8301)
    draw = rng.integers(len(truth), size=(5000, len(truth)))
    for key, values in rows.items():
        scores[key]['paired_selected_minus_method'] = np.quantile(
            (rows['selected'] - values)[draw].mean(axis=1), [0.025, 0.975]
        ).tolist()
    return dict(scores=scores, n=len(truth), genes=int(mask.sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scratch', type=Path)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    records = score(args.scratch, args.results)
    dump(args.results / 'competitive_expanded_specificity.json.gz', records)
    print(records['scores'])
