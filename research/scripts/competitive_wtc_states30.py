"""Predict WTC11 responses in differentiated states using replicated stem-cell measurements."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import norm

from competitive_crispri import dump, load
from competitive_feng_blend import identity_statistic
from competitive_median import file_hash

GAINS = (0.0, 1 / 16, 0.25, 0.5, 1.0)
RETAINED = (0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)
RESPONDERS = (0.25, 0.5, 0.75, 1.0)


def components(libraries, bins=10):
    """Estimate reproducible between-intervention variance separately from library noise."""
    y = np.asarray(libraries, dtype=float)
    if y.ndim != 3 or len(y) < 2 or min(y.shape[1:]) < 1 or not np.isfinite(y).all():
        raise ValueError('Expected at least two complete libraries with aligned targets and genes')
    centered = y - y.mean(axis=1, keepdims=True)
    signal = np.mean(
        [np.mean(centered[i] * centered[j], axis=0) for i, j in combinations(range(len(y)), 2)], axis=0
    )
    noise = centered.var(axis=0, ddof=1).mean(axis=0) / len(y)
    weights = np.zeros(y.shape[-1])
    # Genes in a similar range share a reliability estimate to limit finite-target noise.
    for cols in np.array_split(np.argsort(signal + noise, kind='stable'), min(bins, y.shape[-1])):
        total_signal = max(0.0, float(signal[cols].sum()))
        total = total_signal + noise[cols].sum()
        if total:
            weights[cols] = total_signal / total
    return y.mean(axis=(0, 1)), centered.mean(axis=0), weights


def fit(libraries):
    y = np.asarray(libraries, dtype=float)
    if len(y) != 4:
        raise ValueError('The registered source study has four sequencing libraries')
    candidates = [(a, b) for a in GAINS for b in GAINS]
    losses = {name: np.zeros(len(candidates)) for name in ('calibrated_direct', 'reliability')}
    for pair in combinations(range(4), 2):
        reference = y[[i for i in range(4) if i not in pair]].mean(axis=0)
        common, specific, weights = components(y[list(pair)])
        for method, modifier in [('calibrated_direct', 1.0), ('reliability', weights)]:
            deviation = specific * modifier
            for i, (a, b) in enumerate(candidates):
                losses[method][i] += np.abs(reference - a * common - b * deviation).mean() / 6
    common, specific, weights = components(y)
    methods = {
        'unchanged': np.zeros_like(specific),
        'source_mean': np.broadcast_to(common, specific.shape),
        'direct': common + specific,
    }
    settings = {}
    for name, loss in losses.items():
        best = int(np.argmin(loss))
        a, b = candidates[best]
        methods[name] = a * common + b * specific * (weights if name == 'reliability' else 1.0)
        settings[name] = dict(mean_gain=a, specific_gain=b, validation_mae=float(loss[best]))
    return methods, settings


def detection_grid(counts, rates):
    counts = np.asarray(counts)
    if not len(counts) or np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError('Expected nonnegative molecule counts for control cells')
    rates = np.asarray(rates, dtype=float)
    if not np.isfinite(rates).all() or np.any((rates < 0) | (rates > 1)):
        raise ValueError('Expected a retention probability in [0, 1]')
    # P(at least one detected molecule | n observed initially) = 1 - (1-r)^n.
    frequencies = np.bincount(counts.astype(int)) / counts.size
    return (1 - np.power(1 - rates[:, None], np.arange(len(frequencies)))) @ frequencies


def index(source, required):
    lookup = {g: i for i, g in enumerate(source)}
    if len(lookup) != len(source):
        raise ValueError('Duplicate source identifiers')
    return [lookup[g] for g in required]


def freeze(source, work, plan):
    work.mkdir(parents=True, exist_ok=True)
    with np.load(source / 'observed.npz') as m:
        targets = m['targets'].tolist()
        genes = [g for g in m['genes'].tolist() if g not in targets]
        cols = index(m['genes'].tolist(), genes)
        y = np.stack(
            [
                m['h1_depth_' + s][np.ix_(index(m['targets_' + s].tolist(), targets), cols)]
                for s in ('1', '2', '3', '4')
            ]
        )
        methods, settings = fit(y)
        methods['direct_cell_weighted'] = m['h1_depth'][:, cols]
    for name, keys in [('forecasts', ('joint', 'liu')), ('conditional', ('conditional',))]:
        with np.load(source / (name + '.npz')) as f:
            ix = np.ix_(index(f['targets'].tolist(), targets), index(f['genes'].tolist(), genes))
            for key in keys:
                methods[key] = f[key][ix]
    out = work / 'frozen.npz'
    np.savez_compressed(out, targets=targets, genes=genes, **methods)
    dump(
        work / 'seal.json.gz',
        dict(
            sha256=file_hash(out),
            targets=targets,
            genes=len(genes),
            settings=settings,
            source={
                k: file_hash(source / (k + '.npz')) for k in ('observed', 'forecasts', 'conditional')
            },
            plan=file_hash(plan),
        ),
    )


def combine(source, seal, sample, key, output):
    """Align the two independent forecast components before adding their predicted changes."""
    if file_hash(source) != load(seal)['sha256']:
        raise ValueError('Changed source forecast')
    with np.load(source) as src, np.load(sample) as assay:
        measured = set(assay['genes'].tolist())
        genes = [g for g in src['genes'].tolist() if g in measured]
        targets = assay['targets'].tolist()
        if not genes or not targets:
            raise ValueError('Need common measured genes and target identities')
        ix = np.ix_(index(src['targets'].tolist(), targets), index(src['genes'].tolist(), genes))
        models = {k: src[k][ix] for k in src.files if k not in ('genes', 'targets')}
        models['sampling'] = assay[key][:, index(assay['genes'].tolist(), genes)]
        models['hybrid'] = models['reliability'] + models['sampling']
    np.savez_compressed(output, genes=genes, targets=targets, **models)
    dump(output.with_suffix('.json.gz'), dict(sha256=file_hash(output), sampling=file_hash(sample),
         source=file_hash(source), sampling_key=key))


def score_bank(frozen, expected_hash, observed, out, candidate, scales=('h1_depth', 'wtc_depth')):
    if file_hash(frozen) != expected_hash:
        raise ValueError('Forecast file no longer matches its seal')
    reports = {}
    with np.load(frozen) as fitted, np.load(observed) as receiver:
        targets = receiver['targets'].tolist()
        symbols = set(receiver['genes'].tolist())
        genes = [g for g in fitted['genes'].tolist() if g in symbols]
        receiver_cols = index(receiver['genes'].tolist(), genes)
        ix = np.ix_(index(fitted['targets'].tolist(), targets), index(fitted['genes'].tolist(), genes))
        n = len(targets)
        draws = np.random.default_rng(302611).integers(n, size=(10000, n))
        for scale in scales:
            y = receiver[scale][:, receiver_cols]
            metrics, errors, loo = {}, {}, {}
            for method in fitted.files:
                if method in ('targets', 'genes'):
                    continue
                prediction = fitted[method][ix]
                errors[method] = np.abs(y - prediction).mean(axis=1)
                association, loo[method] = identity_statistic(y, prediction)
                metrics[method] = dict(mae=float(errors[method].mean()), association=association)
            for method, row in metrics.items():
                gain = errors[method] - errors[candidate]
                delta = metrics[candidate]['association'] - row['association']
                leave = loo[candidate] - loo[method]
                se = np.sqrt((n - 1) / n * np.sum((leave - leave.mean()) ** 2))
                row.update(
                    mae_gain=float(gain.mean()),
                    target_mae=errors[method].tolist(),
                    wins=int((gain > 0).sum()),
                    ties=int((gain == 0).sum()),
                    mae_interval=np.quantile(gain[draws].mean(axis=1), [0.025, 0.975]).tolist(),
                    association_gain=delta,
                    association_interval=(delta + np.array([-1, 1]) * norm.ppf(0.975) * se).tolist(),
                )
            reports[scale] = metrics
    dump(
        out,
        dict(
            targets=targets,
            genes=len(genes),
            candidate=candidate,
            forecast_sha256=expected_hash,
            measured_sha256=file_hash(observed),
            reports=reports,
        ),
    )


def evaluate(frozen, seal, observed, out):
    score_bank(frozen, load(seal)['sha256'], observed, out, 'reliability')


def evaluate_oof(frozen, observed, out):
    # Every intervention was excluded from its own iPSC calibration in this bank.
    score_bank(frozen, '3e53ad1c2e8b299fde0ef6ae82af704b6ed6166a96345c7d4596b85554b3cca9',
               observed, out, 'kolf')


def evaluate_hybrid(frozen, observed, out):
    score_bank(frozen, load(frozen.with_suffix('.json.gz'))['sha256'],
               observed, out, 'hybrid', ('h1_depth',))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='stage', required=True)
    for name, options in [
        ('freeze', ('source', 'work', 'plan')),
        ('evaluate', ('frozen', 'seal', 'observed', 'out')),
        ('evaluate-oof', ('frozen', 'observed', 'out')),
        ('combine', ('source', 'seal', 'sample', 'key', 'output')),
        ('evaluate-hybrid', ('frozen', 'observed', 'out')),
    ]:
        q = commands.add_parser(name)
        for option in options:
            q.add_argument(option, type=str if option == 'key' else Path)
    opts = vars(p.parse_args())
    {'freeze': freeze, 'evaluate': evaluate, 'evaluate-oof': evaluate_oof,
     'combine': combine, 'evaluate-hybrid': evaluate_hybrid}[opts.pop('stage')](**opts)
