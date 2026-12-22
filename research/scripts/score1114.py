"""Issue forecasts using visible changes only, then evaluate the committed archive."""
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

from scripts.export1105 import training_rows
from scripts.groups1114 import EXPECTED
from scripts.learn1113 import estimates
from scripts.mask1092 import recover, factors
from scripts.response1079 import credit
from scripts.scale1102 import inputs
from scripts.stress1088 import cross_losses, mixture_grid
from scripts.transfer1096 import apply_weights, digest


NOMINEE = 'adapt_0.05'


def read_locked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Unexpected file {path.name}')
    return np.load(path, allow_pickle=False)


def without_cellarity(covs):
    """Recover unmixed priors algebraically, with no target inputs."""
    retained = {k: covs[k] for k in ('latent', 'direction', 'historical')}
    identity = np.eye(len(covs['latent']))
    past = covs['historical'] - identity
    avg = 0.5 * (past + covs['direction'] - 0.5 * identity)
    return dict(**retained, all_sources=past + 0.5 * identity, joint=avg + 0.25 * identity,
                conservative=avg + 4 * identity)


def learned(path):
    audit = json.loads(Path('results/learn1113.json').read_text())
    if audit['selected'] != NOMINEE:
        raise ValueError('Frozen model mismatch')
    with read_locked(path, audit['checkpoint']) as saved:
        return {key: saved[key] for key in saved.files}


def predict(covs, visible):
    if np.isinf(visible).any() or np.isfinite(visible).sum(1).min() < 256:
        raise ValueError('Require at least 256 measured genes with finite values')
    return estimates(visible, covs, (0.05,))[NOMINEE]


def historical(prev):
    """Rebuild the competing representation ablations from their original training data."""
    panel = json.loads(Path('results/mask1092_checkpoint.json').read_text())
    larger = json.loads(Path('results/export1105_checkpoint.json').read_text())
    _, matrices, cut, covariance, receipts = inputs(prev)
    if json.loads(Path('results/scale1102_issued.json').read_text())['files'] != receipts:
        raise ValueError('Historical training digest mismatch')
    table = pq.read_table(prev / 'acquisition/gene_metadata.parquet', columns=['gene_symbol'])
    lookup = {name: i for i, name in enumerate(table.column(0).to_pylist())}
    idx, external, atlas = covariance(np.array([lookup[k] for k in panel['visible'] + panel['hidden']]))
    values = matrices[:, idx].astype(float)
    eligible = training_rows(values, cut)
    fits = {}
    for version, info, train in [('1092', panel, values[:cut]), ('1105', larger, values[eligible])]:
        with read_locked(prev / f'masked_rna_{version}.npz', info['sha256']) as f:
            a, b = np.hsplit(train, 2)
            np.testing.assert_equal(a, f['a'])
            np.testing.assert_equal(b, f['b'])
            prior = factors(train, external, atlas)
            np.testing.assert_allclose(prior['complete'], f['basis'], atol=1e-10)
            prior['complete'] = f['basis']
            fits[version] = a, b, prior, (f['coeff'], f['size'], float(f['scale']))
    return fits


def competitors(fits, visible):
    weights = json.loads(Path('results/transfer1096_weights.json').read_text())['weights']
    output = {'zero': np.zeros_like(visible),
              'row_mean': np.repeat(np.nanmean(visible, axis=1, keepdims=True), visible.shape[1], axis=1)}
    for version, (a, b, priors, trained) in fits.items():
        methods = recover(a, b, visible, priors, trained)
        methods['source_blend'] = 0.7 * methods['prior_complete'] + 0.3 * methods['ridge']
        methods['training_mean'] = np.broadcast_to(b.mean(0), visible.shape)
        if version == '1092':
            output['transfer1096'] = apply_weights({**output, **methods}, weights)
        output.update({f'{version}_{k}': v for k, v in methods.items()})
    return output


def issue(prev, work):
    roster = json.loads(Path('results/groups1114.json').read_text())
    if {k: v['groups'] for k, v in roster.items()} != EXPECTED:
        raise ValueError('Incomplete test roster')
    covs = learned(work / 'dev/covariances.npz')
    ablated = without_cellarity(covs)
    fits = historical(prev)
    for name, meta in roster.items():
        visible = read_locked(work / 'rna' / f'{name}_input.npy', meta['input'])
        methods = competitors(fits, visible)
        methods['no_cellarity'] = predict(ablated, visible)
        trained = estimates(visible, covs, (0.05,))
        np.testing.assert_allclose(trained['latent'], methods['1105_prior_complete'], atol=1e-10)
        methods.update(trained)
        out = work / 'rna' / f'{name}_predictions.npz'
        np.savez_compressed(out, **methods)
        meta.update(forecasts=digest(out), entries=len(methods))
        print(name, len(methods), file=sys.stderr, flush=True)
    return roster


def evaluate(blocks, nominee=NOMINEE):
    """Average forecasts' losses within programs before aggregating laboratories."""
    losses, hits, batch = {}, {}, {}
    names = None
    for program, strata in blocks.items():
        for label, (truth, methods) in strata.items():
            if names is None:
                names = list(methods)
            if list(methods) != names:
                raise ValueError('Forecast roster changed')
            pred = np.stack(list(methods.values()))
            key = (program, label)
            losses[key] = cross_losses(pred, truth).mean(0)
            hits[key] = np.array([credit(truth, p) for p in pred])
            batch[key] = truth, pred

    rows, w = mixture_grid(names, nominee)
    idx, zero = names.index(nominee), names.index('zero')
    first = {p: [k for k in losses if k[0] == p] for p in blocks}

    def average(values, keys):
        return np.mean([np.mean([values[k] for k in keys if k[0] == p], axis=0)
                        for p in sorted({k[0] for k in keys})], axis=0)

    def errors(keys):
        loss = average(losses, keys)
        return loss.diagonal(), np.sum((w @ loss) * w, axis=1)

    def compare(keys):
        mse, alternatives = errors(keys)
        winner = alternatives.argmin()
        retrieval = average(hits, keys)
        best_id = max((i for i in range(len(names)) if i != idx), key=lambda i: retrieval[i])
        mixed = {k: credit(batch[k][0], np.einsum('m,mij->ij', w[winner], batch[k][1])) for k in keys}
        return dict(mse=mse[idx], best_mse=alternatives[winner], controls=len(w), best=rows[winner],
                    gain_pct=100 * (1 - mse[idx] / alternatives[winner]), relative=mse[idx] / mse[zero],
                    retrieval=retrieval[idx], best_mse_retrieval=average(mixed, keys),
                    best_single_retrieval=names[best_id], best_single_credit=retrieval[best_id],
                    errors=dict(zip(names, mse)), top1=dict(zip(names, retrieval)))

    keys = list(losses)
    pooled = compare(keys)
    best = rows.index(pooled['best'])
    programs = {}
    for program, subset in first.items():
        summary = compare(subset)
        _, alternatives = errors(subset)
        summary.update(shared_mse=alternatives[best],
                       shared_gain_pct=100 * (1 - summary['mse'] / alternatives[best]))
        programs[program] = summary

    def sensitivity(subset):
        a, b = errors(subset)
        return dict(gain_vs_fixed_pct=100 * (1 - a[idx] / b[best]),
                    gain_vs_reselected_pct=100 * (1 - a[idx] / b.min()))

    wins = sum(r['shared_gain_pct'] > 0 for r in programs.values())
    passed = (pooled['gain_pct'] >= 2 and wins >= 2 and pooled['retrieval'] >= pooled['best_mse_retrieval'])
    return dict(nominee=nominee, passed=bool(passed), wins_vs_shared=int(wins), pooled=pooled,
                mean_relative=np.mean([r['relative'] for r in programs.values()]), programs=programs,
                strata={k[1]: compare([k]) for k in keys},
                omit_program={p: sensitivity([k for k in keys if k[0] != p]) for p in first if len(first) > 1},
                omit_stratum={s[1]: sensitivity([k for k in keys if k != s]) for s in keys if len(first[s[0]]) > 1})


def score(work):
    issued = json.loads(Path('results/issued1114.json').read_text())
    if {k: v['groups'] for k, v in issued.items()} != EXPECTED:
        raise ValueError('Unissued test stratum')
    blocks = {}
    for name, rec in issued.items():
        with read_locked(work / 'rna' / f'{name}_predictions.npz', rec['forecasts']) as archive:
            models = {k: archive[k] for k in archive.files}
        y = read_locked(work / 'rna' / f'{name}_held.npy', rec['held'])
        blocks.setdefault(rec['program'], {})[name] = y, models
    return evaluate(blocks)


if __name__ == '__main__':
    phase = {'issue': issue, 'score': score}[sys.argv[1]]
    print(json.dumps(phase(*map(Path, sys.argv[2:])), indent=2, allow_nan=False))
