"""Predict direct RNA detection and variability by thinning the H1 control-cell molecule counts."""

import argparse
import hashlib
from pathlib import Path
import numpy as np
from competitive_crispri import dump, load

RETENTION = np.array([0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0])


def observation(counts, depth, median, threshold, retention, rng):
    detected = (1.0 - np.power(1.0 - retention, counts.astype(float))).mean(axis=0)
    # Two independent realizations per control cell estimate the variance and upper tail.
    mean = np.zeros(counts.shape[1])
    square = mean.copy()
    above = mean.copy()
    for _ in range(2):
        k = rng.binomial(counts, retention)
        observed = np.log1p(k * (median / depth[:, None]))
        mean += observed.mean(axis=0) / 2
        square += np.square(observed).mean(axis=0) / 2
        above += (observed > threshold).mean(axis=0) / 2
    return np.stack([detected, np.maximum(0.0, square - mean * mean), above])


def control_counts(cache, genes, targets):
    import h5py
    from competitive_arc_reference_source import CachedFile

    with h5py.File(CachedFile(cache, 'train'), 'r') as h:
        tags = h['obs/target_gene/categories'].asstr()[:].tolist()
        codes = h['obs/target_gene/codes'][:]
        ntc = codes == tags.index('non-targeting')
        ptr = h['X/indptr'][:].astype(np.int64)
        if h['var/_index'].asstr()[:].tolist() != genes:
            raise ValueError('Assay gene axis changed')
        inverse = np.full(len(genes), -1, int)
        inverse[[genes.index(t) for t in targets]] = np.arange(len(targets))
        lookup = np.cumsum(ntc) - 1
        depth = np.empty(int(ntc.sum()), float)
        counts = np.zeros((len(depth), len(targets)), np.int32)
        for lo in range(0, len(codes), 512):
            hi = min(lo + 512, len(codes))
            if not ntc[lo:hi].any():
                continue
            a, z = ptr[lo], ptr[hi]
            rows = ptr[lo : hi + 1] - a
            values = h['X/data'][a:z]
            positive = inverse[h['X/indices'][a:z]]
            local = np.flatnonzero(ntc[lo:hi])
            depth[lookup[lo + local]] = np.add.reduceat(values, rows[:-1])[local]
            kept = np.flatnonzero(positive >= 0)
            cells = np.searchsorted(rows[1:], kept, side='right') + lo
            use = ntc[cells]
            counts[lookup[cells[use]], positive[kept[use]]] = values[kept[use]].astype(np.int32)
    return counts, depth


def observed_targets(training, names):
    roster = training['targets'].tolist()
    genes = training['genes'].tolist()
    return np.asarray([training['profiles'][roster.index(t), :, genes.index(t)] for t in names])


def methods(panel, truth, train, query):
    # The last retention fraction is one, so basal detection is the original control.
    prior = panel[-1, :, 0]
    errors = np.abs(panel[:, train, 0] - truth[train, 0])
    global_r = int(np.argmin(errors.mean(axis=1)))
    qs = np.quantile(prior[train], [0.25, 0.5, 0.75])
    groups = np.searchsorted(qs, prior)
    conditional = np.full(len(query), global_r)
    for level in range(4):
        part = groups[train] == level
        if part.sum() >= 8:
            conditional[groups[query] == level] = np.argmin(errors[:, part].mean(axis=1))
    forecasts = dict(
        unchanged=panel[-1, query],
        fixed_20_percent=panel[np.where(RETENTION == 0.2)[0][0], query],
        shared_retention=panel[global_r, query],
        expression_binned_retention=panel[conditional, query],
    )
    distance = np.abs(prior[query, None] - prior[train])
    for n in (5, 15, 35):
        near = np.argsort(distance, axis=1, kind='stable')[:, :n]
        forecasts['neighbors_' + str(n)] = truth[train][near].mean(axis=1)
    return forecasts, global_r


def freeze(work, source, results):
    genome = load(results / 'competitive_crispri_genome_frozen.json.gz')
    names = genome['targets']
    genes = genome['genes']
    subjects = [t for t in names if t in genes]
    with np.load(source) as raw:
        control = raw['groups'].tolist().index('non-targeting')
        cols = [raw['genes'].tolist().index(t) for t in subjects]
        threshold = raw['mean'][control, cols] + raw['control_sd'][cols]
        median = float(raw['median'])
    counts, depth = control_counts(work / 'train-cache', genes, subjects)
    bank = np.empty((len(RETENTION), len(subjects), 3))
    # Chunk the gene axis so empirical count matrices and random draws stay small.
    for j, r in enumerate(RETENTION):
        rng = np.random.default_rng(61000 + j)
        for lo in range(0, len(subjects), 24):
            hi = min(lo + 24, len(subjects))
            bank[j, lo:hi] = observation(counts[:, lo:hi], depth, median, threshold[lo:hi], r, rng).T
    with np.load(work / 'training_moments.npz') as training:
        tr = [i for i, t in enumerate(subjects) if t in training['targets'].tolist()]
        truth = np.full((len(subjects), 3), np.nan)
        truth[tr] = observed_targets(training, [subjects[i] for i in tr])
    test = load(results / 'competitive_heterogeneity_frozen.json.gz')['targets']
    query = [subjects.index(t) for t in test]
    ledger = {}
    for fold in np.array_split(np.random.default_rng(727).permutation(tr), 5):
        other = np.setdiff1d(tr, fold)
        scores, _ = methods(bank, truth, other, fold)
        for key, p in scores.items():
            ledger.setdefault(key, []).extend(np.abs(p[:, 0] - truth[fold, 0]).tolist())
    estimates, r = methods(bank, truth, tr, query)
    cv = {k: float(np.mean(v)) for k, v in ledger.items()}
    path = work / 'direct_distribution_bank.npz'
    np.savez_compressed(path, targets=test, **estimates)
    dump(
        results / 'competitive_heterogeneity_direct_frozen.json.gz',
        dict(
            selected=min(cv, key=cv.get),
            validation=cv,
            shared_retention=float(RETENTION[r]),
            input_cells=len(depth),
            training=len(tr),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ),
    )
    print('selected', min(cv, key=cv.get), cv, 'r', RETENTION[r], flush=True)


def score(work, results):
    seal = load(results / 'competitive_heterogeneity_direct_frozen.json.gz')
    path = work / 'direct_distribution_bank.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest() != seal['sha256']:
        raise ValueError('Forecast changed')
    with np.load(path) as b, np.load(work / 'test_moments.npz') as held:
        names = b['targets'].tolist()
        truth = observed_targets(held, names)
        errors = {k: np.abs(b[k] - truth) for k in b.files if k != 'targets'}
    draws = np.random.default_rng(6731).integers(len(names), size=(5000, len(names)))
    reports = {}
    for k, e in errors.items():
        delta = errors[seal['selected']] - e
        reports[k] = dict(
            mae=e.mean(axis=0).tolist(),
            paired_interval=np.quantile(delta[draws].mean(axis=1), [0.025, 0.975], axis=0).tolist(),
        )
    dump(
        results / 'competitive_heterogeneity_direct_scores.json.gz',
        dict(
            n=len(names),
            selected=seal['selected'],
            scores=reports,
            sha256=seal['sha256'],
            endpoints=['detected_fraction', 'log_expression_variance', 'high_fraction'],
        ),
    )
    print([(k, x['mae']) for k, x in reports.items()], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    for k in ('work', 'source', 'results'):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    if a.stage == 'freeze':
        freeze(a.work, a.source, a.results)
    else:
        score(a.work, a.results)
