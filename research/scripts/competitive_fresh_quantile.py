"""Evaluate quantitative cross-lab RNA forecasts on a previously unexamined intervention roster."""

import argparse
import hashlib
from pathlib import Path
import numpy as np

from competitive_crispri import dump, load
from competitive_expanded import partition
from competitive_expanded_inputs import save
from competitive_median import file_hash
from competitive_pluripotent_inputs import feng, nour
from competitive_quantile import fit_slopes, intensity
from competitive_specificity import paired_excess
from predict_expanded_stem import apply


def fresh(atlas_targets, genes, used, count):
    eligible = set(atlas_targets).intersection(genes) - set(used)
    if len(eligible) < count:
        raise ValueError('Insufficient unexamined source interventions')
    order = lambda t: hashlib.sha256(('quantile-prospective-500-v1/' + t).encode()).digest()
    return sorted(eligible, key=order)[:count]


def transform(source, center, scale):
    return np.tanh((source - center) / np.maximum(scale, 0.02))


def freeze(archive, expanded, work, results):
    registry = load(results / 'competitive_expanded_split.json')
    genes, old = registry['genes'], registry['targets']
    used = set(old) | set(load(results / 'competitive_crispri_genome_frozen.json.gz')['targets'])
    for cohort in load(results / 'competitive_identity_frozen.json.gz')['cohorts']:
        used.update(cohort)
    for file in ('competitive_pathway_frozen.json.gz', 'competitive_pathway_kolf_frozen.json.gz'):
        prior = load(results / file)
        for partition_key in ('development', 'validation', 'targets'):
            used.update(prior[partition_key])
    held = fresh(load(archive / 'nour_meta.json')['perts'], genes, used, 500)
    train = registry['splits']['development']
    validation = registry['splits']['validation']
    split = dict(genes=genes, splits=dict(development=train, validation=validation, test=held))
    dump(results / 'competitive_fresh_quantile_split.json', split)
    new = nour(archive, held, genes)
    if not np.isfinite(new).all():
        raise ValueError('Source has a missing target or readout')
    old_names, old_x = partition(expanded / 'source.npz', registry, old)
    development, y = partition(expanded / 'development.npz', registry, train)
    valid, vy = partition(expanded / 'validation.npz', registry, validation)
    donor = old_x[[old_names.index(t) for t in train + validation]]
    save(work / 'source.npz', train + validation + held, genes, np.vstack([donor, new]).astype(np.float32))
    for part in ('development', 'validation'):
        dest = work / (part + '.npz')
        if not dest.exists():
            dest.symlink_to((expanded / dest.name).resolve())
    keep = ~np.isin(genes, old + held) & np.isfinite(y).all(axis=0) & np.isfinite(vy).all(axis=0)
    x = old_x[[old_names.index(t) for t in development]][:, keep]
    v = old_x[[old_names.index(t) for t in valid]][:, keep]
    y, vy = y[:, keep], vy[:, keep]
    mu, sd = x.mean(axis=0), x.std(axis=0)
    x, v, new_features = [transform(a, mu, sd) for a in (x, v, new[:, keep])]
    center = np.median(y, axis=0)
    rms = np.sqrt(np.square(x).mean(axis=1))
    location = np.median(rms)
    scale = np.median(np.abs(rms - location))
    breadth = intensity(x, location, scale)
    vb = intensity(v, location, scale)
    qb = intensity(new_features, location, scale)
    name = 'median'
    ledger = {name: float(np.abs(vy - center).mean())}
    fitted = dict(intercept=center, signed=np.zeros_like(center), common=np.zeros_like(center), gain=0.0)
    for family in ('signed', 'breadth', 'both'):
        for penalty in (0.05, 0.15):
            intercept, signed, common = fit_slopes(y, x, breadth, family, penalty)
            for gain in (0.5, 1.0):
                predicted = center + gain * (intercept + v * signed + vb * common - center)
                key = f'{family}_{penalty:g}_{gain:g}'
                ledger[key] = float(np.abs(vy - predicted).mean())
                if ledger[key] < ledger[name]:
                    name = key
                    fitted = dict(intercept=intercept, signed=signed, common=common, gain=gain)
    estimated = center + fitted['gain'] * (
        fitted['intercept'] + new_features * fitted['signed'] + qb * fitted['common'] - center
    )
    with np.load(expanded / 'expanded_fit.npz') as old_fit:
        if old_fit['genes'].tolist() != genes:
            raise ValueError('Portable project fit gene panel differs')
        previous = apply(old_fit, new)[:, keep]
    dest = work / 'fresh_bank.npz'
    np.savez_compressed(
        dest,
        genes=np.array(genes)[keep],
        targets=np.asarray(held),
        selected=estimated.astype(np.float32),
        previous=previous,
        median=center,
        mean=y.mean(axis=0),
    )
    np.savez_compressed(
        work / 'fresh_fit.npz',
        genes=np.array(genes)[keep],
        center=center,
        mu=mu,
        sd=sd,
        location=location,
        scale=scale,
        **fitted,
    )
    dump(
        results / 'competitive_fresh_quantile_frozen.json.gz',
        dict(
            selected=name,
            validation=ledger,
            development=development,
            held=held,
            historically_excluded=len(used),
            readouts=int(keep.sum()),
            sha256=file_hash(dest),
            fit_sha256=file_hash(work / 'fresh_fit.npz'),
        ),
    )
    print('Frozen', name, len(held), int(keep.sum()), ledger, flush=True)


def score(archive, work, results):
    seal = load(results / 'competitive_fresh_quantile_frozen.json.gz')
    ref = load(results / 'competitive_fresh_quantile_liu.json.gz')
    if (
        file_hash(work / 'fresh_bank.npz') != seal['sha256']
        or file_hash(work / 'liu_bank.npz') != ref['bank_sha256']
    ):
        raise ValueError('Changed frozen profiles')
    with np.load(work / 'fresh_bank.npz') as bank:
        names, genes = bank['targets'].tolist(), bank['genes'].tolist()
        forecasts = {k: bank[k] for k in ('selected', 'previous', 'median', 'mean')}
    with np.load(work / 'liu_bank.npz') as other:
        if names != other['targets'].tolist():
            raise ValueError('Published reference intervention axis differs')
        gene_id = {g: i for i, g in enumerate(other['genes'].tolist())}
        cols = [gene_id[g] for g in genes]
        for k in other.files:
            if k not in ('targets', 'genes'):
                forecasts['ref_' + k] = other[k][:, cols]
    observed = feng(archive, 'GenomeWideScreen', names, genes)
    save(work / 'observed.npz', names, genes, observed)
    present = np.isfinite(observed).sum(axis=1) >= 100
    measured = np.array(names)[present].tolist()
    observed = observed[present]
    keep = np.isfinite(observed).all(axis=0)
    observed = observed[:, keep]
    forecasts['zero'] = np.zeros(len(genes))
    rng = np.random.default_rng(31108)
    draw = rng.integers(len(measured), size=(10000, len(measured)))
    center = forecasts['mean'][keep]
    summary, errors, specificity = {}, {}, {}
    for key, forecast in forecasts.items():
        query = np.broadcast_to(forecast, (len(names), len(genes)))[present][:, keep]
        errors[key] = np.abs(query - observed).mean(axis=1)
        advantage = paired_excess(observed - center, query - center)
        specificity[key] = advantage
        summary[key] = dict(
            mae=float(errors[key].mean()),
            specificity=float(advantage.mean()),
            per_target_mae=errors[key].tolist(),
        )
    for key, row in summary.items():
        gain = errors[key] - errors['selected']
        relative = specificity['previous'] - specificity[key]
        row['previous_specificity_gain'] = float(relative.mean())
        row['previous_specificity_interval'] = np.quantile(
            relative[draw].mean(axis=1), [0.025, 0.975]
        ).tolist()
        row.update(
            mae_reduction=float(gain.mean()),
            interval=np.quantile(gain[draw].mean(axis=1), [0.025, 0.975]).tolist(),
            targets_improved=int(np.sum(gain > 0)),
        )
    dump(
        results / 'competitive_fresh_quantile_scores.json.gz',
        dict(
            names=measured,
            genes=int(keep.sum()),
            scores=summary,
            frozen_sha256=seal['sha256'],
            liu_sha256=ref['bank_sha256'],
        ),
    )
    print(
        'Scored',
        len(measured),
        int(keep.sum()),
        {k: round(v['mae'], 7) for k, v in summary.items()},
        flush=True,
    )


def score_matched(work, results):
    seal = load(results / 'competitive_fresh_quantile_matched_liu.json.gz')
    project_seal = load(results / 'competitive_fresh_quantile_frozen.json.gz')
    if (
        file_hash(work / 'matched_liu.npz') != seal['bank_sha256']
        or file_hash(work / 'fresh_bank.npz') != project_seal['sha256']
    ):
        raise ValueError('Frozen comparator or project forecast changed')
    with (
        np.load(work / 'observed.npz') as measured,
        np.load(work / 'fresh_bank.npz') as original,
        np.load(work / 'matched_liu.npz') as ref,
    ):
        names, genes = measured['targets'].tolist(), measured['genes'].tolist()
        all_names = original['targets'].tolist()
        if ref['targets'].tolist() != all_names or original['genes'].tolist() != genes:
            raise ValueError('Incompatible comparison axes')
        valid = np.isfinite(measured['effect']).all(axis=0)
        if int(valid.sum()) != seal['downstream_genes']:
            raise ValueError('Final and validation gene panels differ')
        truth = measured['effect'][:, valid]
        indices = [all_names.index(t) for t in names]
        lookup = {g: i for i, g in enumerate(ref['genes'].tolist())}
        columns = [lookup[g] for g, use in zip(genes, valid) if use]
        forecasts = {k: original[k][indices][:, valid] for k in ('selected', 'previous')}
        center = original['mean'][valid]
        for method in ref.files:
            if method not in ('targets', 'genes'):
                forecasts['ref_' + method] = ref[method][np.ix_(indices, columns)]
    rng = np.random.default_rng(31108)
    draw = rng.integers(len(names), size=(10000, len(names)))
    errors = {k: np.abs(pred - truth).mean(axis=1) for k, pred in forecasts.items()}
    summary = {}
    for key, pred in forecasts.items():
        delta = errors[key] - errors['selected']
        summary[key] = dict(
            mae=float(errors[key].mean()),
            specificity=float(paired_excess(truth - center, pred - center).mean()),
            error_reduction_vs_conditional=float(delta.mean()),
            paired_interval=np.quantile(delta[draw].mean(axis=1), [0.025, 0.975]).tolist(),
        )
    dump(
        results / 'competitive_fresh_quantile_matched_scores.json.gz',
        dict(
            n=len(names),
            genes=int(valid.sum()),
            scores=summary,
            selection=seal['best'],
            comparator_sha256=seal['bank_sha256'],
            project_sha256=project_seal['sha256'],
        ),
    )
    print(
        'Validation-MAE selection', seal['selected'], {k: v['mae'] for k, v in summary.items()}, flush=True
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score', 'matched'))
    for key in ('atlas', 'expanded', 'work', 'results'):
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    if a.stage == 'freeze':
        a.work.mkdir(parents=True, exist_ok=True)
        freeze(a.atlas, a.expanded, a.work, a.results)
    elif a.stage == 'matched':
        score_matched(a.work, a.results)
    else:
        score(a.atlas, a.work, a.results)
