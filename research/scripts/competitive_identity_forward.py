"""Test the frozen portable quantitative map on two larger cohorts outside its original 1,000 genes."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_expanded import partition
from competitive_pluripotent import row_correlations
from predict_expanded_stem import apply
from competitive_specificity import paired_excess


def run(expanded, identity, results):
    registry = load(results / 'competitive_expanded_split.json')
    fit = load(results / 'competitive_expanded_frozen.json.gz')
    reg_id = load(results / 'competitive_identity_frozen.json.gz')
    portable = expanded / 'expanded_fit.npz'
    if (
        hashlib.sha256(portable.read_bytes()).hexdigest()
        != (results / 'competitive_expanded_portable_sha256.txt').read_text().strip()
    ):
        raise ValueError('Portable fit changed')
    with (
        np.load(identity / 'identity_observed.npz') as held,
        np.load(identity / 'identity_fit.npz') as original,
    ):
        if held['genes'].tolist() != original['genes'].tolist():
            raise ValueError('The two assay panels differ')
        genes = held['genes'].tolist()
        targets = held['targets'].tolist()
        y = held['effect'].astype(float)
        source = original['source'][[original['targets'].tolist().index(t) for t in targets]]
    names, all_source = partition(expanded / 'source.npz', registry, registry['targets'])
    train, train_y = partition(expanded / 'development.npz', registry, fit['development'])
    ix = [names.index(t) for t in train]
    cols = [registry['genes'].index(g) for g in genes]
    # Recover the original scalar from all original development outputs, then project to the shared panel.
    tr = all_source[ix][:, fit['gene_indices']]
    orig_y = train_y[:, fit['gene_indices']]
    downstream = ~np.isin(np.asarray(registry['genes'])[fit['gene_indices']], registry['targets'])
    x0 = tr - tr.mean(axis=0)
    y0 = orig_y - orig_y.mean(axis=0)
    gain = (x0[:, downstream] * y0[:, downstream]).sum() / (x0[:, downstream] ** 2).sum()
    gain *= fit['choices']['direct_donor']['gain']
    mean = train_y[:, cols].mean(axis=0)
    direct = mean + gain * (source - all_source[ix][:, cols].mean(axis=0))
    with np.load(portable) as stored:
        positions = {g: i for i, g in enumerate(stored['genes'].tolist())}
        keep = [positions[g] for g in genes]
        params = {k: stored[k][keep] for k in ('source_mean', 'receiving_mean', 'slope')}
        params['gain'] = stored['gain']
        pred = apply(params, source)
    table = dict(
        portable=pred,
        direct=direct,
        mean=np.broadcast_to(mean, y.shape),
        raw_donor=source,
        zero=np.zeros_like(y),
    )
    reports = []
    for cohort in [*reg_id['cohorts'], targets]:
        take = np.isin(targets, cohort) & np.isfinite(y).all(axis=1)
        truth = y[take]
        rng = np.random.default_rng(561)
        boot = rng.integers(len(truth), size=(4000, len(truth)))
        records = {}
        scores = {}
        for k, p in table.items():
            projected = p[take]
            corr = row_correlations(truth - mean, projected - mean)
            errors = np.mean(np.abs(truth - projected), axis=1)
            specific = paired_excess(truth - mean, projected - mean)
            records[k] = np.stack([corr, errors, specific], axis=1)
            scores[k] = dict(
                centered_corr=float(corr.mean()),
                pairing_advantage=float(specific.mean()),
                absolute_error=float(errors.mean()),
                raw_corr=float(row_correlations(truth, projected).mean()),
            )
        for k, diffs in records.items():
            paired = records['portable'] - diffs
            scores[k]['paired_interval'] = np.quantile(
                paired[boot].mean(axis=1), [0.025, 0.975], axis=0
            ).tolist()
        reports.append(dict(n=int(take.sum()), scores=scores))
        print(
            len(truth),
            [(k, round(s['centered_corr'], 4), round(s['absolute_error'], 6)) for k, s in scores.items()],
            flush=True,
        )
    dump(
        results / 'competitive_identity_forward_scores.json.gz',
        dict(
            cohorts=reports,
            genes=len(genes),
            portable_sha256=hashlib.sha256(portable.read_bytes()).hexdigest(),
        ),
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('expanded', 'identity', 'results'):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    run(a.expanded, a.identity, a.results)
