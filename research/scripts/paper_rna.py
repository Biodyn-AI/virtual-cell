"""Reanalyse the locked GSE199800 packets without fitting or selecting any predictor."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.apply1118 import paired_table
from scripts.replicate1118 import occurrences, symbol_map
from scripts.response1079 import credit
from scripts.score1114 import read_locked
from scripts.transfer1096 import digest

INPUTS = {
    'roster': Path('results/replicate1118_issued.json'),
    'report': Path('results/replicate1118_scores.json'),
    'fit': Path('results/replicate1118_fit.json'),
    'panel': Path('results/mask1092_checkpoint.json'),
}
METHODS = {'1105': '1105_fixed_complete', '1114': 'adapt_0.05', '1118': 'repeat',
           'same_ablation': 'same_ablation', 'zero': 'zero'}
DRAWS = 10_000
SEED = 1118


def order_groups(line, first):
    """Consecutive input records only. Physical plate membership is unknown."""
    if line == 'du145':
        return np.r_[0, np.cumsum(np.diff(first) > 30)]
    if line == 'lncap':
        return first // 96
    raise ValueError('Unknown cell line')


def assignment_controls(y, p, groups):
    """Compare against a group mean and all permutations of the predictions."""
    expected = np.empty(y.shape[:2])
    common = np.empty_like(expected)
    for g in np.unique(groups):
        ix = groups == g
        subset = p[:, ix]
        # E[(Y-P)^2] = (Y-E[P])^2 + Var(P). Each member is equally likely.
        diff = y[:, ix] - subset.mean(axis=1, keepdims=True)
        common[:, ix] = (diff**2).mean(axis=2)
        expected[:, ix] = (diff**2 + subset.var(axis=1, keepdims=True)).mean(axis=2)
        variance = ((subset - subset.mean(axis=1, keepdims=True))**2).mean(axis=(1, 2))
        np.testing.assert_allclose((expected[:, ix] - common[:, ix]).mean(1), variance,
                                   atol=1e-13, rtol=0.)
    return expected, common


def paired_scores(y, p, groups):
    """Each result retains both directions and all matched condition rows."""
    if (y.ndim != 3 or y.shape[0] != 2 or p.shape != y.shape or groups.shape != (y.shape[1],)
            or not np.isfinite(y).all() or not np.isfinite(p).all()):
        raise ValueError('Require two complete aligned arrays and one group per pair')
    scores = {'zero': (y**2).mean(2), 'copy': ((y - y[::-1])**2).mean(2)}
    for name, target in [('same', y), ('cross', y[::-1])]:
        loss = ((target - p)**2).mean(2)
        scores[name] = loss
        for label, blocks in [('global', np.zeros_like(groups)), ('order', groups)]:
            expected, common = assignment_controls(target, p, blocks)
            scores[f'{name}_{label}_match'] = expected - loss
            scores[f'{name}_{label}_vs_mean'] = common - loss
    scores['penalty'] = scores['cross'] - scores['same']
    check = ((p[0] - p[1]) * (y[0] - y[1])).mean(axis=1)
    np.testing.assert_allclose(scores['penalty'].mean(0), check, atol=1e-13, rtol=0.)
    return scores


def cluster_means(values, labels, rng, draws=DRAWS):
    """Resample labels, not genes or directions. Keep repeated exposures together."""
    categories, indices = np.unique(labels, return_inverse=True)
    count = len(categories)
    totals = np.zeros((count, len(values)))
    np.add.at(totals, indices, np.column_stack(list(values.values())))
    weights = rng.multinomial(count, np.full(count, 1/count), size=draws)
    samples = (weights @ totals) / (weights @ np.bincount(indices))[:, None]
    return dict(zip(values, samples.T, strict=True))


def relative_to_copy(zero, model, copy, lower):
    """Copying is a privileged reference and may itself have higher MSE than zero."""
    if lower <= 0 or zero <= copy:
        return None
    return (zero - model) / (zero - copy)


def load_line(folder, source, line, meta, panel, lookup):
    """Reconstruct original inputs and targets from the pinned count file in source order."""
    raw = source / f'GSE199800_oncoloop_{line}_counts.csv.gz'
    if digest(raw) != meta['source']:
        raise ValueError('Count archive changed')
    with gzip.open(raw, 'rb') as stream:
        next(stream)
        keys = [row.split(b';', 1)[0].decode().strip('"') for row in stream]
    positions = occurrences(keys)
    compounds = [keys[i].rsplit('_', 2)[0] for i in positions[:, 0]]
    groups = order_groups(line, positions[:, 0])
    if not all(keys[i] == keys[j] for i, j in positions):
        raise ValueError('Unmatched row keys')
    matrix, n, duplicates = paired_table(raw, lookup, panel['visible'] + panel['hidden'])
    if n != meta['rows'] or len(positions) != meta['pairs'] or duplicates:
        raise ValueError('Unexpected row population or technical copies')
    parts = np.dsplit(matrix, 2)
    for key, part, width in zip(('input', 'held'), parts, (502, 497), strict=True):
        locked = read_locked(folder / f'{line}_{key}.npy', meta[key])
        np.testing.assert_equal(locked, part)
        valid = np.isfinite(locked[0, 0])
        if valid.sum() != width or not (np.isfinite(locked) == valid).all():
            raise ValueError('Changed measurement coverage')
    valid = np.isfinite(parts[1][0, 0])
    return parts[1][:, :, valid], valid, compounds, groups


def replay(folder, line, meta, report, y, valid):
    """Verify every individual archived error and both previously selected pooled mixtures."""
    saved = {k: [] for k in set(METHODS.values()) | {'same_2.0'}}
    errors = [{}, {}]
    for bank in range(2):
        packet = folder / f'{line}_{bank}_predictions.npz'
        with read_locked(packet, meta[f'forecast_{bank}']) as f:
            if set(f.files) != set(report['other_repeat']['programs'][line]['errors']):
                raise ValueError('Method roster changed')
            for key in f.files:
                p = f[key][:, valid]
                if key in saved:
                    saved[key].append(p)
                for direction in (0, 1):
                    mse = ((p - y[bank ^ direction])**2).mean()
                    errors[direction][key] = errors[direction].get(key, 0.) + mse/2
    predictions = {name: np.stack(saved[k]) for name, k in METHODS.items()}
    predictions['shared_same'] = .6 * predictions['1114'] + .4 * np.stack(saved['same_2.0'])
    predictions['shared_cross'] = .4 * predictions['1114'] + .6 * predictions['same_ablation']
    for direct, which, target, recorded in (
            (errors[0], 'same_repeat', y, 'shared_same'),
            (errors[1], 'other_repeat', y[::-1], 'shared_cross')):
        summary = report[which]['programs'][line]
        archived = summary['errors']
        np.testing.assert_allclose([direct[k] for k in archived], list(archived.values()),
                                   rtol=0., atol=1e-12)
        np.testing.assert_allclose(((predictions[recorded] - target)**2).mean(), summary['shared_mse'],
                                   rtol=0., atol=1e-12)
    return predictions, len(errors[0])


def line_scores(y, forecasts, groups, line, report):
    scores = {}
    top1 = {}
    for model, p in forecasts.items():
        for endpoint, target, name in [('same', y, 'same_repeat'), ('cross', y[::-1], 'other_repeat')]:
            scores[f'{model}_{endpoint}'] = ((target - p)**2).mean(2)
            if model in METHODS:
                hit = np.mean([credit(t, v) for t, v in zip(target, p, strict=True)])
                expected = report[name]['programs'][line]['top1'][METHODS[model]]
                np.testing.assert_allclose(hit, expected, rtol=0., atol=1e-12)
                top1[f'{model}_{endpoint}'] = hit
    for model in ('1114', '1118'):
        paired = paired_scores(y, forecasts[model], groups)
        scores.update({f'{model}_{key}': v for key, v in paired.items()
                       if key.endswith(('_match', '_vs_mean')) or key == 'penalty'})
    scores['copy'] = ((y - y[::-1])**2).mean(2)
    scores['copy_gain'] = scores['zero_cross'] - scores['copy']
    for endpoint in ('same', 'cross'):
        scores['1118_minus_1114_' + endpoint] = scores['1118_' + endpoint] - scores['1114_' + endpoint]
        for model in ('1114', '1118'):
            scores[f'{model}_{endpoint}_gain'] = scores['zero_' + endpoint] - scores[model + '_' + endpoint]
    top1['copy'] = np.mean([credit(y[i], y[1-i]) for i in range(2)])
    extra = report['prior_hidden_measurement'][line]
    np.testing.assert_allclose([scores['copy'].mean(), top1['copy']], [extra['mse'], extra['retrieval']],
                               atol=1e-12, rtol=0.)
    return scores, top1


def derived(means):
    """Absolute benefits have a ratio only if their same-measurement denominator is positive."""
    ratios = {}
    for model in ('1114', '1118'):
        for scope in ('global', 'order'):
            same = means[f'{model}_same_{scope}_match']
            cross = means[f'{model}_cross_{scope}_match']
            ratios[f'{model}_{scope}_retention'] = cross / same if np.all(same > 0) else None
        for outcome in ('same', 'cross'):
            ratios[f'{model}_{outcome}_skill'] = 1 - means[f'{model}_{outcome}'] / means[f'zero_{outcome}']
    return ratios


def summarize(scores, groups, labels, rng):
    paired = {k: v.mean(0) for k, v in scores.items()}
    center = {k: v.mean() for k, v in paired.items()}
    draws = cluster_means(paired, labels, rng)
    draws.update(derived(draws))
    intervals = {k: np.quantile(v, [.025, .975]).tolist() for k, v in draws.items() if v is not None}
    ratios = derived(center)
    for model in ('1114', '1118'):
        ratios[f'{model}_relative_to_copy'] = relative_to_copy(
            center['zero_cross'], center[f'{model}_cross'], center['copy'], intervals['copy_gain'][0])
        # A positive 2.5th percentile alone cannot guarantee valid denominators in all draws.
        if ratios[f'{model}_relative_to_copy'] is not None and np.all(draws['copy_gain'] > 0):
            share = (draws['zero_cross'] - draws[f'{model}_cross']) / draws['copy_gain']
            intervals[f'{model}_relative_to_copy'] = np.quantile(share, [.025, .975]).tolist()
    omissions = {}
    for g in np.unique(groups):
        omitted = {k: v[groups != g].mean() for k, v in paired.items()}
        omissions[str(g)] = {**omitted, **derived(omitted)}
    return {'means': center, 'ratios': ratios, 'intervals': intervals, 'omit_order_group': omissions,
            'directions': {k: v.mean(1).tolist() for k, v in scores.items()}}


def analyze(archive, source):
    inputs = {k: json.loads(f.read_text()) for k, f in INPUTS.items()}
    folder = archive / 'replication'
    hgnc = folder / 'hgnc_complete_set.txt'
    if (digest(hgnc) != inputs['fit']['hgnc']['sha256']
            or digest(folder / 'issued.json') != digest(INPUTS['roster'])
            or digest(folder / 'score.json') != digest(INPUTS['report'])):
        raise ValueError('Released roster, scores or HGNC lookup changed')
    lookup = symbol_map(hgnc)
    report = inputs['report']
    rng = np.random.default_rng(SEED)
    by_line = {}
    for line in ('du145', 'lncap'):
        meta = inputs['roster'][line]
        y, valid, compounds, groups = load_line(folder, source, line, meta, inputs['panel'], lookup)
        forecasts, count = replay(folder, line, meta, report, y, valid)
        scores, top1 = line_scores(y, forecasts, groups, line, report)
        by_line[line] = dict(pairs=len(compounds), compound_clusters=len(set(compounds)),
                             order_groups=np.bincount(groups).tolist(), verified_individual_models=count,
                             retrieval=top1, **summarize(scores, groups, compounds, rng))
    def equal(key):
        return {k: np.mean([d[key][k] for d in by_line.values()]) for k in by_line['du145'][key]}

    pooled = equal('means')
    sources = [*INPUTS.values(), Path('docs/paper_rna_plan.md'), Path('docs/paper_rna_sensitivity.md')]
    return {
        'study': 'Columbia GSE199800, retrospective analysis of 1118', 'seed': SEED, 'draws': DRAWS,
        'sources': {str(f): digest(f) for f in sources}, 'by_line': by_line,
        'equal_lines': {'means': pooled, 'ratios': derived(pooled), 'retrieval': equal('retrieval')},
    }


def plot(findings, prefix):
    """Render the three controls on the original MSE scale, with distinct axis ranges."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = ['#176680', '#b34719', '#54616f']
    labels = ['Same measurement', 'Paired measurement', 'Copy measured hidden genes (panel A)']
    specifications = [
        ('gain', 'A    Zero contrast', [-15, -10, -5, 0, 5, 10, 15], (-17, 19)),
        ('order_match', 'B    Shuffled assignment', [0, 4, 8, 12], (-1, 14)),
        ('order_vs_mean', 'C    Group mean', [-3, 0, 3, 6], (-4, 8)),
    ]
    with plt.rc_context({'font.size': 8, 'text.color': '#172b40', 'axes.labelcolor': '#172b40',
                         'svg.fonttype': 'none', 'svg.hashsalt': 'paper-rna'}):
        fig, axes = plt.subplots(1, 3, figsize=(7.15, 3.1), sharey=True)
        fig.subplots_adjust(left=.151, right=.985, bottom=.185, top=.758, wspace=.23)
        rows = [3., 2., .7, -.3]
        for ax, (suffix, title, ticks, bounds) in zip(axes, specifications, strict=True):
            ax.set_title(title, fontsize=8.5, loc='left', fontweight='bold', color='#172b40')
            ax.set_xticks(ticks)
            ax.set_xlim(bounds)
            ax.set_ylim(-.86, 3.56)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, colors='#31475c', pad=3)
            ax.axvline(0, color='#8c9dad', linewidth=.8)
            ax.axhline(1.35, color='#c9d2db', linewidth=.6)
            for idx, line in enumerate(('du145', 'lncap')):
                panel = findings['by_line'][line]
                for j, model in enumerate(('1114', '1118')):
                    row = rows[2*idx + j]
                    for m, target in enumerate(('same', 'cross')):
                        key = f'{model}_{target}_{suffix}'
                        lo, hi = np.array(panel['intervals'][key]) * 1e3
                        x = panel['means'][key] * 1e3
                        y = row + (.145 if m == 0 else -.145)
                        ax.plot([lo, hi], [y, y], color=colors[m], linewidth=1.5)
                        ax.plot(x, y, marker='os'[m], ms=5, color=colors[m], mec='white', mew=.55)
                if suffix == 'gain':
                    y = rows[2*idx] - .5
                    ax.plot(np.array(panel['intervals']['copy_gain'])*1e3, [y, y], color=colors[2])
                    ax.plot(panel['means']['copy_gain']*1e3, y, 'D', ms=5, color=colors[2], mec='white', mew=.55)
        axes[0].set_yticks(rows, ['DU145   1114', '1118', 'LNCaP   1114', '1118'])
        handles = [Line2D([], [], marker=m, ms=5, linestyle='', color=c) for m, c in zip('osD', colors)]
        fig.legend(handles, labels, ncols=3, frameon=False, loc='upper center',
                   handletextpad=.22, columnspacing=1.4)
        fig.supxlabel('Reference MSE − prediction MSE (× 1,000)     ·     Positive values favor prediction',
                      fontsize=8, y=.025)
        fig.savefig(prefix.with_suffix('.svg'), metadata={'Date': None})
        svg = prefix.with_suffix('.svg')
        svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
        fig.savefig(prefix.with_suffix('.png'), dpi=240)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Root of the 1113 transfer archive')
    parser.add_argument('source', type=Path, help='GSE199800 directory containing both raw count files')
    parser.add_argument('--out', type=Path, default=Path('results/paper_rna.json'))
    parser.add_argument('--figure', action='store_true', help='Save the corresponding SVG and PNG')
    args = parser.parse_args()
    findings = analyze(args.archive, args.source)
    args.out.write_text(json.dumps(findings, indent=2, allow_nan=False) + '\n')
    if args.figure:
        plot(findings, args.out)


if __name__ == '__main__':
    main()
