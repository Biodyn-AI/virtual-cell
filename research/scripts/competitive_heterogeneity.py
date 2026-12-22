"""Forecast and test single-cell detection, variance and upper-tail expression in H1."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load

ENDPOINTS = ('detected_fraction', 'log_expression_variance', 'high_fraction')


def select_panel(genes, mean, perturbations):
    eligible = [i for i, g in enumerate(genes) if g not in perturbations and mean[i] > 0.01]
    by_expression = sorted(eligible, key=lambda i: (mean[i], genes[i]))
    selected = []
    for band in np.array_split(by_expression, 8):
        selected.extend(
            sorted(
                band,
                key=lambda i: hashlib.sha256(('single-cell-observation-01/' + genes[i]).encode()).digest(),
            )[:64]
        )
    return sorted({int(i) for i in selected} | {i for i, g in enumerate(genes) if g in perturbations})


def two_state(control, mu, new_mu):
    """Change the frequency of positive cells while keeping their conditional moments fixed."""
    p, var, high = control
    new_mu = np.atleast_2d(np.maximum(0.0, new_mu))
    positive = np.divide(mu, p, out=np.ones_like(mu), where=p > 0)
    quadratic = np.divide(var + mu * mu, p, out=np.zeros_like(var), where=p > 0)
    new_p = np.clip(np.divide(new_mu, positive, out=np.zeros_like(new_mu), where=positive > 0), 0, 1)
    new_v = np.maximum(0.0, new_p * quadratic - (new_p * positive) ** 2)
    new_high = new_p * np.divide(high, p, out=np.zeros_like(high), where=p > 0)
    return np.stack([new_p, new_v, new_high], axis=1)


def collect(cache, source, panel, threshold, split, output):
    import h5py
    from competitive_arc_reference_source import CachedFile

    with np.load(source) as original:
        median = float(original['median'])
        genes = original['genes'].tolist()
        stored = original['mean']
        base_targets = original['groups'].tolist()
    back = np.full(len(genes), -1, int)
    back[panel] = np.arange(len(panel))
    with h5py.File(CachedFile(cache, split), 'r', rdcc_nbytes=4 << 20) as h:
        if h['var/_index'].asstr()[:].tolist() != genes:
            raise ValueError('HDF5 RNA axis changed')
        ptr = h['X/indptr'][:].astype(np.int64)
        tags = h['obs/target_gene/categories'].asstr()[:].tolist()
        codes = h['obs/target_gene/codes'][:]
        sums = np.zeros((4, len(tags) * len(panel)), float)
        for lo in range(0, len(codes), 512):
            hi = min(lo + 512, len(codes))
            first, last = ptr[lo], ptr[hi]
            values = h['X/data'][first:last]
            col = back[h['X/indices'][first:last]]
            local = ptr[lo : hi + 1] - first
            depth = np.add.reduceat(values, local[:-1])
            kept = np.flatnonzero((col >= 0) & (values > 0))
            cell = np.searchsorted(local[1:], kept, side='right')
            g = col[kept]
            y = np.log1p(values[kept].astype(np.float32) / (depth[cell] / median).astype(np.float32)).astype(
                float
            )
            key = codes[lo:hi][cell].astype(np.int64) * len(panel) + g
            for i, w in enumerate((None, y, y * y, y > threshold[g])):
                sums[i] += np.bincount(key, weights=w, minlength=sums.shape[1])
    count = np.bincount(codes.astype(int))
    fractions, means, second, high = sums.reshape(4, len(tags), len(panel)) / count[None, :, None]
    if np.any(fractions > 1 + 1e-9):
        raise ValueError('A gene has multiple positive entries in a cell')
    expected = stored[[base_targets.index(t) for t in tags]][:, panel]
    if np.max(np.abs(means - expected)) > 2e-6:
        raise ValueError('Readout disagrees with independently reconstructed cellular means')
    profiles = np.stack([fractions, np.maximum(0, second - means**2), high], axis=1)
    np.savez_compressed(
        output, genes=np.asarray(genes)[panel], targets=tags, means=means, profiles=profiles, n=count
    )
    print(split, len(tags), int(count.sum()), len(panel), flush=True)


def fit_observer(train):
    names = train['targets'].tolist()
    ctrl = names.index('non-targeting')
    ix = [i for i in range(len(names)) if i != ctrl]
    y = train['profiles'][ix]
    m = train['means'][ix]
    center = m.mean(axis=0)
    dx = m - center
    cov = (dx[:, None, :] * (y - y.mean(axis=0))).sum(axis=0)
    var = (dx * dx).sum(axis=0)
    # Preserve a common-slope prior for genes with little measurable intervention variation.
    weight = np.median(var) * 0.1
    shared = cov.sum(axis=1) / np.maximum(1e-12, var.sum())
    slope = (cov + weight * shared[:, None]) / np.maximum(1e-12, var + weight)
    return dict(
        mean_profile=y.mean(axis=0),
        center=center,
        slope=slope,
        control=train['profiles'][ctrl],
        mu=train['means'][ctrl],
    )


def forecasts(observer, means):
    m = observer
    reg = m['mean_profile'] + (means - m['center'])[:, None, :] * m['slope']
    reg[:, 0] = np.clip(reg[:, 0], 0, 1)
    reg[:, 1] = np.maximum(reg[:, 1], 0)
    reg[:, 2] = np.clip(reg[:, 2], 0, reg[:, 0])
    shape = reg.shape
    return dict(
        training_mean=np.broadcast_to(m['mean_profile'], shape),
        unchanged=np.broadcast_to(m['control'], shape),
        two_state=two_state(m['control'], m['mu'], means),
        regression=reg,
    )


def freeze(work, source, kolf, results):
    with np.load(source) as raw:
        genes = raw['genes'].tolist()
        ctrl = raw['groups'].tolist().index('non-targeting')
        axis = load(results / 'competitive_crispri_genome_frozen.json.gz')
        allowed = select_panel(genes, raw['mean'][ctrl], axis['targets'])
        threshold = raw['mean'][ctrl, allowed] + raw['control_sd'][allowed]
    collect(work / 'train-cache', source, allowed, threshold, 'train', work / 'training_moments.npz')
    with np.load(work / 'training_moments.npz') as training, np.load(kolf) as forecast:
        observer = fit_observer(training)
        if forecast['genes'].tolist() != genes:
            raise ValueError('Forecast bank genes differ')
        targets = forecast['targets'].tolist()
        # The published six-source bank contains deltas from its H1 control.
        nominal = forecast['liu_six_calibrated_unit_gain'][:, allowed]
        params = forecasts(observer, np.maximum(0.0, observer['mu'] + nominal))
    out = work / 'cell_distribution_bank.npz'
    np.savez_compressed(out, **params, targets=targets, genes=np.asarray(genes)[allowed])
    dump(
        results / 'competitive_heterogeneity_frozen.json.gz',
        dict(
            targets=targets,
            genes=np.asarray(genes)[allowed].tolist(),
            indices=allowed,
            threshold=threshold.tolist(),
            sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
            quantitative_input='liu_six_calibrated_unit_gain',
            endpoints=list(ENDPOINTS),
        ),
    )
    print('sealed', targets[:2], allowed[:2], flush=True)


def score(work, source, results):
    info = load(results / 'competitive_heterogeneity_frozen.json.gz')
    bank = work / 'cell_distribution_bank.npz'
    if hashlib.sha256(bank.read_bytes()).hexdigest() != info['sha256']:
        raise ValueError('Bank differs from registration')
    collect(
        work / 'test-cache',
        source,
        info['indices'],
        np.array(info['threshold']),
        'test',
        work / 'test_moments.npz',
    )
    with (
        np.load(work / 'training_moments.npz') as tr,
        np.load(work / 'test_moments.npz') as test,
        np.load(bank) as archive,
    ):
        order = [test['targets'].tolist().index(t) for t in info['targets']]
        truth = test['profiles'][order]
        predictions = {key: archive[key] for key in archive.files if key not in ('genes', 'targets')}
        oracle = forecasts(fit_observer(tr), test['means'][order])
        predictions.update({'oracle_' + k: oracle[k] for k in ('regression', 'two_state')})
    axis = load(results / 'competitive_crispri_genome_frozen.json.gz')
    mask = ~np.isin(info['genes'], axis['targets'])
    errors = {}
    scores = {}
    for k, p in predictions.items():
        e = np.abs(p - truth)
        errors[k] = e[:, :, mask].mean(axis=2)
        direct = np.stack(
            [e[i, :, info['genes'].index(t)] for i, t in enumerate(info['targets']) if t in info['genes']]
        )
        scores[k] = dict(downstream=errors[k].mean(axis=0).tolist(), direct=direct.mean(axis=0).tolist())
    rng = np.random.default_rng(1116)
    ix = rng.integers(len(truth), size=(4000, len(truth)))
    for k, e in errors.items():
        scores[k]['paired_versus_unchanged'] = np.quantile(
            (e - errors['unchanged'])[ix].mean(axis=1), [0.025, 0.975], axis=0
        ).tolist()
    dump(
        results / 'competitive_heterogeneity_scores.json.gz',
        dict(
            n=len(truth),
            downstream_genes=int(mask.sum()),
            direct_targets=sum(t in info['genes'] for t in info['targets']),
            scores=scores,
            sha256=info['sha256'],
        ),
    )
    print([(k, v['downstream']) for k, v in scores.items()], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    for k in ('work', 'source', 'bank', 'results'):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    if a.stage == 'freeze':
        freeze(a.work, a.source, a.bank, a.results)
    else:
        score(a.work, a.source, a.results)
