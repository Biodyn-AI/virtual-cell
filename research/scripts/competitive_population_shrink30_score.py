"""Evaluate coherent H1 cell populations and authorize an original test only from validation."""

import argparse
from pathlib import Path

import numpy as np

from competitive_arc_reference import digest
from competitive_arc_reference_pds import Profiles, published
from competitive_crispri import dump, load
from competitive_de_rank_score import frame
from competitive_luan import assay, index
from competitive_luan_des import official_functions
from competitive_population_score import aggregate, paired
from competitive_population_shrink30 import select_rule
from competitive_population_sparse_score import classification, rates


def score(split, work, parent, results, out, decision):
    bank = work / 'means.npz'
    seal = load(work / 'seal.json.gz')
    if digest(bank) != seal['sha256']:
        raise ValueError('Changed candidate means')
    rules = [m.removesuffix('_empirical') for m in seal['fixed_methods']]
    models = rules
    if split == 'test':
        if seal.get('validation_only'):
            raise ValueError('This follow-up is restricted to H1 validation')
        previously = load(decision)
        if previously['means_sha256'] != seal['sha256'] or previously['selected'] not in rules:
            raise ValueError('No authorized test forecast')
        models = [previously['selected']]
    raw = parent / 'raw'
    base = parent / 'derived'
    old_scores = load(parent / 'receipts' / f'{split}.json.gz')
    with np.load(bank) as frozen:
        genes = frozen['genes'].tolist()
        targets = frozen[split + '_targets'].tolist()
        counts = frozen[split + '_counts']
        control = frozen['control']
    if targets != old_scores['targets'] or digest(base / 'joint-means.npz') != seal['joint_sha256']:
        raise ValueError('Changed baseline bank or intervention order')
    measured_ctrl, measured, n, _ = assay(raw / f'official_{split}_means.npz', targets, genes)
    if not np.array_equal(n[1:], counts):
        raise ValueError('Cell counts differ')
    with np.load(raw / ('validation.npz' if split == 'validation' else 'exact-de.npz')) as ref:
        positions = np.ix_(index(ref['targets'], targets), index(ref['genes'], genes))
        p = ref['p' if split == 'validation' else 'p_real']
        if split == 'test':
            with np.load(raw / 'precision.npz') as patch:
                p.ravel()[patch['i_real']] = patch['p_real']
        truth = frame(
            p[positions], ref['fc' if split == 'validation' else 'fc_real'][positions], targets, genes
        )
    shape = (len(targets), len(genes))
    observed = truth['fdr'].to_numpy().reshape(shape) < 0.05
    pds = published(raw / 'arc_cell_eval_066.zip')
    summary, per, classes, comparisons = {}, {}, {}, {}
    draws = np.random.default_rng(301146).integers(len(targets), size=(10000, len(targets)))
    with official_functions(raw / 'arc_cell_eval_066.zip') as (types, metric, operators):
        for rule in ['old', *models]:
            folder, forecast, key = (
                (base, base / 'joint-means.npz', 'signed25') if rule == 'old' else (work, bank, rule)
            )
            label = key + '_empirical'
            with (
                np.load(forecast) as f,
                np.load(folder / f'{split}-de.npz') as precalc,
                np.load(folder / f'{split}-precision.npz') as native,
            ):
                if (
                    precalc['targets'].tolist() != targets
                    or precalc['genes'].tolist() != genes
                    or not np.array_equal(precalc['counts'], counts)
                ):
                    raise ValueError('Simulated population axes or counts changed')
                if precalc['sha256'].item() != digest(forecast):
                    raise ValueError('Simulated cells differ from registered forecast')
                desired = f[split + '_' + key]
                p = precalc['p_' + label]
                p.ravel()[native['i_' + label]] = native['p_' + label]
                predicted = frame(p, precalc['fc_' + label], targets, genes)
            overlaps = metric.de_overlap_metric(
                types.initialize_de_comparison(truth, predicted),
                k=None,
                metric='overlap',
                fdr_threshold=0.05,
                sort_by=types.DESortBy.ABS_FOLD_CHANGE,
            )
            ranks = pds(
                Profiles(measured - measured_ctrl, desired - control, targets, genes),
                metric='l1',
                exclude_target_gene=True,
            )
            values = dict(
                des=[overlaps[t] for t in targets],
                pds=[ranks[t] for t in targets],
                mae=np.abs(desired - measured).mean(axis=1).tolist(),
            )
            decisions = predicted['fdr'].to_numpy().reshape(shape) < 0.05
            observed_counts = classification(decisions, observed)
            s = {k: float(np.mean(v)) for k, v in values.items()}
            s['aggregate'] = float(aggregate(s, operators))
            s.update({k: float(v) for k, v in rates(observed_counts).items()})
            s.update({k: int(v.sum()) for k, v in observed_counts.items()})
            summary[rule], per[rule], classes[rule] = s, values, observed_counts
            print(
                rule,
                {
                    k: round(s[k], 5)
                    for k in ('des', 'pds', 'mae', 'aggregate', 'precision', 'recall', 'call_rate')
                },
                flush=True,
            )
        np.testing.assert_allclose(
            summary['old']['aggregate'],
            old_scores['summary']['signed25_empirical']['aggregate'],
            atol=1e-10,
            rtol=0,
        )
        for rule in models:
            diff = paired(per[rule], per['old'], draws, operators)
            for k in ('pds', 'mae'):
                d = np.asarray(per[rule][k]) - per['old'][k]
                diff[k] = float(d.mean())
                diff[k + '_interval'] = np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist()
            current, prior = rates(classes[rule], draws), rates(classes['old'], draws)
            for k in current:
                diff[k] = summary[rule][k] - summary['old'][k]
                diff[k + '_interval'] = np.quantile(current[k] - prior[k], [0.025, 0.975]).tolist()
            comparisons[rule] = diff
        if split == 'validation':
            prior_null = load(results / 'competitive_population_sparse_validation.json.gz')
            if prior_null['targets'] != targets or prior_null['measured_calls'] != int(observed.sum()):
                raise ValueError('Unmodified-cell null used a different validation population')
            summary['sampled_controls'] = prior_null['summary']['null']
            chosen = select_rule(summary, rules)
            if seal.get('validation_only'):
                from competitive_population_shrink30_direction import qualifies

                chosen = 'projected' if qualifies(summary['projected'], summary['old']) else None
            dump(
                decision,
                dict(selected=chosen, means_sha256=seal['sha256'], split=split, targets=len(targets)),
            )
        else:
            external = load(results / 'competitive_luan_des_verified.json.gz')
            bulk = load(results / 'competitive_luan_scores.json.gz')
            if external['targets'] != targets or bulk['targets'] != targets:
                raise ValueError('External comparator order differs')
            for k in ('Luan_V5', 'liu_six_calibrated_selected_gain'):
                baseline = bulk['metrics'][k if k == 'Luan_V5' else k + '_nonnegative']
                row = dict(
                    des=external['methods'][k]['per_target_des'],
                    pds=baseline['pds'],
                    mae=baseline['mae'],
                )
                summary[k] = {m: float(np.mean(v)) for m, v in row.items()}
                summary[k]['aggregate'] = float(aggregate(summary[k], operators))
                comparisons[models[0] + '_vs_' + k] = paired(per[models[0]], row, draws, operators)
    dump(
        out,
        dict(
            split=split,
            targets=targets,
            genes=len(genes),
            means_sha256=seal['sha256'],
            precision_sha256=digest(work / f'{split}-precision.npz'),
            measured_calls=int(observed.sum()),
            summary=summary,
            per_target=per,
            confusion={k: {q: a.tolist() for q, a in z.items()} for k, z in classes.items()},
            paired=comparisons,
            decision=load(decision),
        ),
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('split', choices=('validation', 'test'))
    for key in ('work', 'parent', 'results', 'out', 'decision'):
        cli.add_argument(key, type=Path)
    score(**vars(cli.parse_args()))
