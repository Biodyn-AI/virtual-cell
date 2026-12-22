"""Cross-replicate RNA estimator with source-only calibration."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.linalg import solve

from scripts.learn1113 import correlation_prior, normalize
from scripts.paired1081 import column
from scripts.score1114 import learned, predict
from scripts.stress1088 import cross_losses
from scripts.transfer1096 import digest, fit_weights


MEMBERS = ('cross_0.2', 'cross_2.0', 'same_0.5', 'adapt_0.05', 'row_mean', 'zero')


def symbol_map(path):
    with path.open() as f:
        rows = [(r['entrez_id'], r['symbol']) for r in csv.DictReader(f, delimiter='\t')
                if r['status'] == 'Approved' and r['entrez_id'] and r['symbol']]
    ids, symbols = (Counter(k) for k in zip(*rows))
    return {i: s for i, s in rows if ids[i] == 1 and symbols[s] == 1}


def collapse(ids, lookup):
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate ID')
    return [lookup.get(i, 'id:' + i) for i in ids]


def occurrences(keys):
    grouped = defaultdict(list)
    for i, key in enumerate(keys):
        if not key.startswith(('DMSO_', 'MOCK_')):
            grouped[key].append(i)
    return np.array([v for v in grouped.values() if len(v) == 2], dtype=int).reshape(-1, 2)


def pairs(keys, replicates):
    grouped = defaultdict(list)
    for i, (key, r) in enumerate(zip(keys, replicates, strict=True)):
        grouped[key].append((r, i))
    return np.array([[i for r, i in sorted(v)] for v in grouped.values()
                     if sorted(r for r, i in v) == [1, 2]], dtype=int).reshape(-1, 2)


def matrices(first, second):
    """Keep the repeated design intact, swapping A and B in the reverse direction."""
    xa, ya = np.hsplit(first, 2)
    xb, yb = np.hsplit(second, 2)
    x, y = np.vstack([xa, xb]), np.vstack([ya, yb])
    if not np.all(np.isfinite(x) == np.isfinite(x[0])) or not np.all(np.isfinite(y) == np.isfinite(y[0])):
        raise ValueError('Use one consistent feature mask')
    # Unassayed genes contribute no entries to the regression, never to the score.
    x = np.nan_to_num(x)
    weight = x.shape[1] / np.sum(x**2)
    return np.array([weight * (x.T @ v) for v in (x, np.nan_to_num(np.vstack([yb, ya])), np.nan_to_num(y))])


def paired_ridge(cov, visible):
    xx, cross, same = cov
    mask = np.isfinite(visible[0])
    if not np.all(np.isfinite(visible) == mask):
        raise ValueError('Inconsistent query mask')
    methods = {}
    for amount in (0.2, 0.5, 2.0):
        gram = xx[np.ix_(mask, mask)] + amount * np.eye(mask.sum())
        projection = solve(gram, visible[:, mask].T, assume_a='pos').T
        methods[f'cross_{amount}'] = projection @ cross[mask]
        methods[f'same_{amount}'] = projection @ same[mask]
    return methods


def refit(base, cell):
    """Remove the entire held Cellarity source from all affected components."""
    identity = np.eye(len(cell))
    past = base['historical'] - identity
    shared = (7 * past + cell) / 8
    joint = (shared + base['direction'] - 0.5 * identity) / 2
    return dict(base, new_assay=cell + identity, all_sources=shared + 0.5 * identity,
                joint=joint + 0.25 * identity, conservative=joint + 4 * identity)


def sources(reserve, panel):
    path = reserve / 'rna/GSE306429/GSE306429_combined_pseudobulk.h5ad'
    if digest(path) != json.loads(Path('results/learn1113.json').read_text())['training_file']:
        raise ValueError('Development set changed')
    with h5py.File(path) as f:
        obs = f['obs']
        cells, drugs, doses, reps = [column(obs, k) for k in ('cell_id', 'compound_name', 'dose_uM', 'replicate')]
        values = f['layers/counts'][:]
        genes = f['var/_index'].asstr()[:]
    covs, experiments = [], []
    for cell in np.unique(cells):
        idx = np.flatnonzero(cells == cell)
        selected = pairs(zip(drugs[idx], doses[idx]), reps[idx].astype(int))
        if len(selected) < 10:
            raise ValueError('Training source with insufficient repeats')
        banks = [normalize(values[idx[pick]], genes, panel, np.zeros(len(selected), int)) for pick in selected.T]
        experiments.append(banks)
        covs.append(correlation_prior(normalize(values[idx], genes, panel, np.zeros(len(idx), int))))
    return experiments, covs


def train(reserve, work):
    spec = json.loads(Path('results/mask1092_checkpoint.json').read_text())
    base = learned(work / 'dev/covariances.npz')
    experiments, cells = sources(reserve, spec['visible'] + spec['hidden'])
    for k, v in refit(base, np.mean(cells, axis=0)).items():
        np.testing.assert_allclose(v, base[k], atol=1e-10)
    covariances = [matrices(a, b) for a, b in experiments]
    losses = []
    for i, (a, b) in enumerate(experiments):
        def other(values):
            return np.mean(values[:i] + values[i+1:], axis=0)
        x = np.vstack([a, b])[:, :512]
        y = np.vstack([b, a])[:, 512:]
        models = paired_ridge(other(covariances), x)
        models['adapt_0.05'] = predict(refit(base, other(cells)), x)
        models['row_mean'] = np.repeat(np.nanmean(x, axis=1, keepdims=True), 512, axis=1)
        models['zero'] = np.zeros_like(x)
        losses.append(cross_losses(np.stack([models[key] for key in MEMBERS]), y).mean(0))
    weights = fit_weights(losses)
    model = work / 'replication/paired.npy'
    np.save(model, np.mean(covariances, axis=0))
    ref = work / 'replication/hgnc_complete_set.txt'
    receipt = json.loads(ref.with_suffix('.txt.receipt.json').read_text())
    if receipt['sha256'] != digest(ref):
        raise ValueError('HGNC reference changed')
    return dict(weights=dict(zip(MEMBERS, weights)), cell_source_pairs=[len(a) for a, b in experiments],
                components=dict(zip(MEMBERS, np.mean(losses, axis=0).diagonal())),
                calibration_error=weights @ np.mean(losses, axis=0) @ weights,
                model=digest(model), hgnc=receipt)


if __name__ == '__main__':
    print(json.dumps(train(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
