"""Redistribute fixed expression shifts through a shared set of responding H1 cells."""

import argparse
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load

FRACTIONS = {'quarter': 0.25, 'half': 0.5, 'all': 1.0}
CAP = float(np.log1p(53912.0))


def respond(sample, means, fraction, ceiling=CAP):
    if not 0 < fraction <= 1 or np.any((means < 0) | (means > ceiling)):
        raise ValueError('The responder fraction or requested expression is outside physical bounds')
    cells = sample.astype(float, copy=True)
    if cells.ndim != 2 or cells.shape[0] != len(means) or not cells.shape[1]:
        raise ValueError('Invalid control expression matrix')
    cut = int(np.ceil(fraction * cells.shape[1]))
    shift = np.asarray(means, dtype=float) * cells.shape[1] - cells.sum(axis=1)
    increase, decrease = np.maximum(shift, 0), np.maximum(-shift, 0)
    for member in (slice(0, cut), slice(cut, None)):
        pool = cells[:, member]
        if not pool.size:
            continue
        present = pool > 0
        available = pool.sum(axis=1)
        take = np.minimum(decrease, available)
        factor = np.divide(take, available, out=np.zeros_like(take), where=available > 0)
        pool *= 1 - factor[:, None]
        decrease -= take
        for allowed in (present, ~present):
            headroom = (ceiling - pool) * allowed
            capacity = headroom.sum(axis=1)
            add = np.minimum(increase, capacity)
            factor = np.divide(add, capacity, out=np.zeros_like(add), where=capacity > 0)
            pool += factor[:, None] * headroom
            increase -= add
    return cells.astype(np.float32)


def freeze(parent, out, plan):
    from competitive_arc_reference import digest

    out.mkdir(parents=True, exist_ok=True)
    original = parent / 'derived/joint-means.npz'
    if digest(original) != load(parent / 'receipts/seal.json.gz')['sha256']:
        raise ValueError('Changed parent forecast')
    with np.load(original) as f:
        fields = {
            k: f[k]
            for k in (
                'genes',
                'control',
                'validation_targets',
                'validation_counts',
                'test_targets',
                'test_counts',
            )
        }
        for split in ('validation', 'test'):
            # The means, target axes and cell counts stay bitwise identical for all candidates.
            means = f[split + '_signed25']
            for k in FRACTIONS:
                fields[split + '_' + k] = means
    bank = out / 'means.npz'
    np.savez_compressed(bank, **fields)
    dump(
        out / 'seal.json.gz',
        dict(
            sha256=digest(bank),
            joint_sha256=digest(original),
            plan_sha256=digest(plan),
            fixed_methods=[k + '_empirical' for k in FRACTIONS],
            fractions=FRACTIONS,
            cap=CAP,
        ),
    )


def simulate(split, parent, work, decision=None):
    from scipy.stats import false_discovery_control, mannwhitneyu
    from competitive_arc_reference import digest
    from competitive_luan_de import OriginalCounts, fold, real_mwu
    from competitive_luan_float32 import candidates
    from competitive_population_render import sample_cells

    bank = work / 'means.npz'
    seal = load(work / 'seal.json.gz')
    if digest(bank) != seal['sha256']:
        raise ValueError('Changed mean forecast')
    names = list(FRACTIONS)
    if split == 'test':
        gate = load(decision)
        if gate['selected'] not in FRACTIONS or gate['means_sha256'] != seal['sha256']:
            raise ValueError('The validation result did not qualify a responder model')
        names = [gate['selected']]
    with np.load(bank) as f:
        genes = f['genes'].tolist()
        targets = f[split + '_targets'].tolist()
        counts = f[split + '_counts']
        means = f[split + '_quarter'].astype(np.float32)
    controls = OriginalCounts(parent / 'train-ranges', 'train', [], genes)
    if len(controls.labels) != 38176:
        raise ValueError('Wrong training controls')
    draw = sample_cells(targets, counts, len(controls.labels), split)
    bounds = len(controls.labels) + np.r_[0, counts.cumsum()]
    labels = np.repeat(np.arange(len(targets) + 1), np.r_[len(controls.labels), counts]).astype(np.int32)
    p = {k: np.empty(means.shape, dtype=float) for k in names}
    fc = {k: np.empty_like(means) for k in names}
    error = dict.fromkeys(names, 0.0)
    for lo in range(0, len(genes), 64):
        hi = min(lo + 64, len(genes))
        ref = controls.normalized(lo, hi, 53912.0)
        original = [np.ascontiguousarray(ref[:, ids]) for ids in draw]
        ref_mean = ref.mean(axis=1)
        matrix = np.empty((hi - lo, len(labels)), dtype=np.float32)
        matrix[:, : len(controls.labels)] = ref
        for k in names:
            observed = np.empty_like(means[:, lo:hi])
            for i, template in enumerate(original):
                target = means[i, lo:hi]
                values = respond(template, target, FRACTIONS[k])
                matrix[:, bounds[i] : bounds[i + 1]] = values
                observed[i] = values.mean(axis=1, dtype=np.float32)
                error[k] = max(
                    error[k], float(np.max(np.abs(values.mean(axis=1, dtype=float) - target)))
                )
            p[k][:, lo:hi] = real_mwu(matrix, labels)
            fc[k][:, lo:hi] = fold(observed, ref_mean)
        if lo % 2048 == 0:
            print(split, hi, len(genes), flush=True)
    if max(error.values()) > 1e-5:
        raise ValueError(f'Mean-expression drift: {error}')
    fields = dict(
        sha256=np.array(seal['sha256']),
        genes=np.array(genes),
        targets=np.array(targets),
        counts=counts,
        methods=np.array([k + '_empirical' for k in names]),
        mean_errors=np.array(list(error.values())),
    )
    for k in names:
        fields['p_' + k + '_empirical'] = p[k]
        fields['fc_' + k + '_empirical'] = fc[k]
    np.savez_compressed(work / (split + '-de.npz'), **fields)
    # Original SciPy recomputes every near-threshold p value, plus 300 distant values per law.
    checked = {}
    report = {}
    for n, k in enumerate(names):
        flagged, near, threshold = candidates(p[k], 301146 + n)
        before = false_discovery_control(p[k].ravel()) < 0.05
        for lo in range(0, len(genes), 64):
            hi = min(lo + 64, len(genes))
            if not flagged[:, lo:hi].any():
                continue
            ref = controls.normalized(lo, hi, 53912.0)
            for i, j in np.argwhere(flagged[:, lo:hi]):
                cells = respond(ref[j : j + 1, draw[i]], means[i, lo + j : lo + j + 1], FRACTIONS[k])
                v = mannwhitneyu(cells[0], ref[j], alternative='two-sided', use_continuity=True).pvalue
                p[k][i, lo + j] = v if np.isfinite(v) else 1.0
        after = false_discovery_control(p[k].ravel()) < 0.05
        if np.any((before != after) & ~near.ravel()):
            raise ValueError('Unexpected FDR change outside audited boundary')
        indices = np.flatnonzero(flagged)
        checked['i_' + k + '_empirical'] = indices
        checked['p_' + k + '_empirical'] = p[k].ravel()[indices]
        report[k] = dict(
            checked=len(indices),
            boundary=int(near.sum()),
            threshold=threshold,
            changed=int((before != after).sum()),
            max_mean_error=error[k],
        )
    np.savez_compressed(work / (split + '-precision.npz'), **checked)
    dump(work / (split + '-precision.json.gz'), report)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    f = sub.add_parser('freeze')
    for key in ('parent', 'out', 'plan'):
        f.add_argument(key, type=Path)
    s = sub.add_parser('simulate')
    s.add_argument('split', choices=('validation', 'test'))
    for key in ('parent', 'work'):
        s.add_argument(key, type=Path)
    s.add_argument('--decision', type=Path)
    args = vars(cli.parse_args())
    {'freeze': freeze, 'simulate': simulate}[args.pop('stage')](**args)
