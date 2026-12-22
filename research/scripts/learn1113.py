"""Estimate the reliability of cross-gene predictors from a single visible panel."""
from collections import Counter
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.linalg import solve

from scripts.paired1081 import column
from scripts.response1079 import credit
from scripts.transfer1096 import digest


def normalize(values, genes, panel, strata):
    """Cellarity rows are already aggregated. Compare to a depth-weighted reference."""
    if not np.isfinite(values).all() or np.min(values) < 0:
        raise ValueError('Need count-like input')
    counts = Counter(genes)
    index = {k: i for i, k in enumerate(genes) if counts[k] == 1}
    outside = ~np.isin(genes, panel)
    depth = values[:, outside].sum(axis=1, dtype=float)
    if np.min(depth) <= 0:
        raise ValueError('No nonpanel depth')
    y = np.full((len(values), len(panel)), np.nan)
    for j, g in enumerate(panel):
        if g in index:
            y[:, j] = values[:, index[g]]
    for s in np.unique(strata):
        take = np.asarray(strata) == s
        ref = y[take].sum(0) / depth[take].sum()
        y[take] = np.log2(1 + 1e4 * y[take] / depth[take, None]) - np.log2(1 + 1e4 * ref)
    return y


def correlation_prior(x):
    # Unit energy per signature, equal weight per program at the next level.
    z = np.nan_to_num(x, nan=0.)
    z /= np.maximum(1e-12, np.linalg.norm(z, axis=1, keepdims=True))
    return (z.T @ z) * (z.shape[1] / len(z))


def conditional(cov, q):
    """Return exact leave-one-gene-out visible predictions and full hidden estimates."""
    ok = np.isfinite(q[0])
    if not np.array_equal(np.isfinite(q), np.broadcast_to(ok, q.shape)) or ok.sum() < 2:
        raise ValueError('Batch by the visible mask')
    sub = q[:, ok]
    v = np.flatnonzero(ok)
    block = cov[np.ix_(v, v)]
    precision = solve(block, np.eye(len(v)), assume_a='pos')
    weighted = sub @ precision
    # In a Gaussian model the conditional residual is (precision x)_i / precision_ii.
    return sub - weighted / precision.diagonal(), weighted @ cov[v, q.shape[1]:]


def combine(visible, target, measured, anchor, strength):
    """Row-specific ridge adjustment of a fixed prior, with no labels or other rows."""
    scale = np.maximum(1e-12, np.sum(measured**2, axis=1))
    gram = visible.transpose(0, 2, 1) @ visible
    rhs = visible.transpose(0, 2, 1) @ (measured - visible @ anchor)[..., None]
    penalty = strength * scale[:, None, None] * np.eye(len(anchor))
    shift = np.linalg.solve(gram + penalty, rhs)
    return (target @ (anchor[:, None] + shift)).squeeze(-1)


def candidate_covariances(tahoe, basis, programs, cellarity):
    identity = np.eye(len(basis))
    prior = basis @ basis.T + identity
    past = np.mean(programs, axis=0)
    shared = (past * len(programs) + cellarity) / (len(programs) + 1)
    return {
        'latent': prior,
        'direction': tahoe + 0.5 * identity,
        'historical': past + identity,
        'new_assay': cellarity + identity,
        'all_sources': shared + 0.5 * identity,
        'joint': 0.5 * (shared + tahoe) + 0.25 * identity,
        'conservative': 0.5 * (shared + tahoe) + 4 * identity,
    }


STRENGTHS = (0.001, 0.01, 0.05, 0.2, 1.0)


def estimates(visible, covs, strengths=STRENGTHS):
    measured = visible[:, np.isfinite(visible[0])]
    h = visible.shape[1]
    predictions = [conditional(cov, visible) for cov in covs.values()]
    # The visible reconstruction of a row mean must also leave out the target.
    row = ((measured.sum(1, keepdims=True) - measured) / (measured.shape[1] - 1),
           np.repeat(measured.mean(1, keepdims=True), h, axis=1))
    design, forecast = (np.stack(a, axis=-1) for a in zip(row, *predictions))
    anchor = np.zeros(len(predictions) + 1)
    anchor[1:3] = [0.7, 0.3]
    methods = {key: pair[1] for key, pair in zip(covs, predictions, strict=True)}
    methods['fixed_direction'] = forecast @ anchor
    for strength in strengths:
        methods[f'adapt_{strength}'] = combine(design, forecast, measured, anchor, strength)
    return methods


def training_sources(prev):
    sources = {}
    for folder in ('other', 'transfer'):
        for file in sorted((prev / folder).glob('*.npz')):
            if file.stem.endswith('_forecast'):
                continue
            with np.load(file) as f:
                if 'profiles' in f:
                    key = 'Nadig' if folder == 'transfer' else json.loads(str(f['meta']))['team']
                    sources.setdefault(key, []).append(f['profiles'])
    if len(sources) != 7 or sum(map(len, sources.values())) != 8:
        raise ValueError('Development roster mismatch')
    return sources


def train(prev, reserve, work):
    checkpoint = prev / 'masked_rna_1105.npz'
    if digest(checkpoint) != json.loads(Path('results/export1105_checkpoint.json').read_text())['sha256']:
        raise ValueError('Checkpoint mismatch')
    with np.load(checkpoint) as f:
        panel = np.r_[f['visible'], f['hidden']]
        tahoe = correlation_prior(np.column_stack([f['a'], f['b']]))
        basis = f['basis']
    # Open only the newly assigned development program.
    file = reserve / 'rna/GSE306429/GSE306429_combined_pseudobulk.h5ad'
    source = json.loads(Path('results/validation1106_sources.json').read_text())['rna']['studies']['GSE306429']
    if digest(file) != source['files'][0]['sha256']:
        raise ValueError('Cellarity input mismatch')
    with h5py.File(file, 'r') as f:
        cells = column(f['obs'], 'cell_id')
        if len(np.unique(cells)) != 10 or len(cells) != 1737 or b'' in cells:
            raise ValueError('Invalid cell identifiers')
        new = normalize(f['layers/counts'][:], f['var/_index'].asstr()[:], panel, cells)
    added = np.mean([correlation_prior(new[cells == cell]) for cell in np.unique(cells)], axis=0)
    sources = training_sources(prev)
    cov = {k: np.mean([correlation_prior(x) for x in files], axis=0) for k, files in sources.items()}
    audits = {}
    for name, files in sources.items():
        others = [v for k, v in cov.items() if k != name]
        kernels = candidate_covariances(tahoe, basis, others, added)
        scores = []
        for batch in files:
            x, y = np.hsplit(batch, 2)
            models = estimates(x, kernels)
            models['zero'] = np.zeros_like(x)
            scores.append({key: [np.nanmean((y - pred)**2), credit(y, pred)] for key, pred in models.items()})
        audits[name] = {k: np.mean([s[k] for s in scores], axis=0).tolist() for k in scores[0]}
    summary = {}
    for name in next(iter(audits.values())):
        records = list(audits.values())
        summary[name] = dict(mse=np.mean([v[name][0] for v in records]),
                             relative=np.mean([v[name][0] / v['zero'][0] for v in records]),
                             retrieval=np.mean([v[name][1] for v in records]))
    winner = min((f'adapt_{s}' for s in STRENGTHS), key=lambda k: summary[k]['relative'])
    full = candidate_covariances(tahoe, basis, list(cov.values()), added)
    model = work / 'dev/covariances.npz'
    np.savez_compressed(model, **full)
    return dict(training_file=source['files'][0]['sha256'], training_rows=len(new),
                checkpoint=digest(model), selected=winner, summary=summary, by_program=audits)


if __name__ == '__main__':
    print(json.dumps(train(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
