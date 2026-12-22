"""Filter shared variation in donor RNA before predicting responses in an independent iPSC assay."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import norm

from competitive_crispri import dump, load
from competitive_expanded import partition
from competitive_expanded_inputs import save
from competitive_expanded_liu import forecast
from competitive_feng_blend import identity_statistic
from competitive_median import file_hash
from competitive_pluripotent_inputs import feng, nour
from competitive_specificity import paired_excess
from predict_expanded_stem import apply

PREFIX = 'competitive_feng_denoise30'
SALT = 'feng-denoise-20261130-v1/'
PRIMARY = ('shrunk_slope', 'tuned_liu', 'scaled_donor', 'previous_blend')


def reserve(source, genes, used, count):
    unique = {t for t, n in Counter(source).items() if n == 1}
    eligible = unique.intersection(genes) - used
    return sorted(eligible, key=lambda t: sha256((SALT + t).encode()).digest())[:count]


def covariance_basis(source, rank):
    """Use the smaller intervention Gram matrix to obtain gene-space principal axes."""
    center = source.mean(axis=0)
    sd = source.std(axis=0)
    if not np.any(sd > 0):
        raise ValueError('No donor variation on the downstream panel')
    scale = np.maximum(sd, np.median(sd[sd > 0]))
    x = (source - center) / scale
    values, vectors = np.linalg.eigh(x @ x.T)
    keep = np.flatnonzero(values > max(1e-12, values[-1] * 1e-12))[::-1][:rank]
    basis = (vectors[:, keep].T @ x) / np.sqrt(values[keep, None])
    return center, scale, basis


def filter_signature(query, center, scale, basis, shared, remainder):
    x = (query - center) / scale
    projected = (x @ basis.T) @ basis
    return center + scale * (remainder * x + (shared - remainder) * projected)


def select_rule(ledger):
    base = ledger['unfiltered_mean']
    eligible = [
        key
        for key, value in ledger.items()
        if value['mae'] <= base['mae'] and value['association'] >= base['association']
    ]
    return min(
        eligible, key=lambda k: (ledger[k]['mae'], -ledger[k]['association'], k != 'unfiltered_mean', k)
    )


def exclusions(results):
    def get(name):
        return load(results / (name if name.endswith('.json') else name + '.json.gz'))

    prior = get('competitive_feng_blend_roster')
    others = set(get('competitive_wtc11_frozen')['all_library_targets'])
    others.update(get('competitive_turin_frozen')['targets'])
    others.update(get('competitive_de_rank_keshet')['forecast']['targets'])
    groups = {
        'newer_external_studies': others,
        'previous_blend': set(prior['held']),
        'h1': set(get('competitive_crispri_genome_frozen')['targets']),
        'expanded': set(get('competitive_expanded_split.json')['targets']),
        'identity': set().union(*get('competitive_identity_frozen')['cohorts']),
        'previous_quantile': set(get('competitive_fresh_quantile_frozen')['held']),
        'open_entry': set(get('competitive_open2026_frozen')['targets']),
        'pluripotent': set().union(*get('competitive_pluripotent_split.json')['splits'].values()),
    }
    for name in ('competitive_pathway_frozen', 'competitive_pathway_kolf_frozen'):
        x = get(name)
        groups[name] = set(x['development'] + x['validation'] + x['targets'])
    return set.union(*groups.values()), others, prior['genes']


def prepare(atlas, training, work, results):
    work.mkdir(parents=True, exist_ok=True)
    registry = load(results / 'competitive_expanded_split.json')
    genes = registry['genes']
    used, additional, previous_panel = exclusions(results)
    source_targets = load(atlas / 'nour_meta.json')['perts']
    held = reserve(source_targets, genes, used, 500)
    if len(held) < 3:
        raise ValueError('Too few remaining donor interventions')
    retained = set(previous_panel) - set(held) - additional
    panel = [g for g in genes if g in retained]
    columns = np.array([i for i, g in enumerate(genes) if g in retained])
    dev, valid = [registry['splits'][k] for k in ('development', 'validation')]
    old_names, source = partition(training / 'source.npz', registry, registry['targets'])
    train_names, truth = partition(training / 'development.npz', registry, dev)
    valid_names, validation = partition(training / 'validation.npz', registry, valid)
    truth, validation = truth[:, columns], validation[:, columns]
    new = nour(atlas, held, genes)
    if not all(np.isfinite(x).all() for x in (truth, validation, new)):
        raise ValueError('Missing registered value in the donor or development panels')
    if len(panel) < 100:
        raise ValueError('Too few available downstream genes')
    position = {t: i for i, t in enumerate(old_names)}

    def take_old(names):
        return source[[position[t] for t in names]]

    save(
        work / 'source.npz',
        dev + valid + held,
        genes,
        np.vstack([take_old(dev + valid), new]).astype(np.float32),
    )
    for name in ('development.npz', 'validation.npz'):
        link = work / name
        if not link.exists():
            link.symlink_to((training / name).resolve())
    dump(
        work / 'split.json.gz',
        dict(genes=genes, splits=dict(development=dev, validation=valid, test=held)),
    )
    np.savez_compressed(work / 'panel.npz', genes=np.array(panel))
    with np.load(training / 'expanded_fit.npz') as existing:
        if existing['genes'].tolist() != genes:
            raise ValueError('Incompatible original slope axis')
        params = {k: existing[k][columns] for k in ('receiving_mean', 'source_mean', 'slope')}
        params['gain'] = existing['gain']
    tx, vx = take_old(train_names)[:, columns], take_old(valid_names)[:, columns]
    qx = new[:, columns]
    center, scale, basis = covariance_basis(tx, 64)
    med = np.median(truth, axis=0)
    mean = params['receiving_mean']
    np.testing.assert_allclose(mean, truth.mean(0), rtol=1e-12, atol=1e-12)
    centers = {'mean': mean, 'median': med, 'midpoint': (mean + med) / 2}
    ledger, rules = {}, {}

    def consider(name, rank, shared, residual):
        filtered = (
            vx if rank == 0 else filter_signature(vx, center, scale, basis[:rank], shared, residual)
        )
        predicted = apply(params, filtered)
        for location, intercept in centers.items():
            query = (predicted + (intercept - mean)).astype(np.float32)
            key = name + '_' + location
            ledger[key] = dict(
                mae=float(np.abs(validation - query).mean(axis=1).mean()),
                association=float(paired_excess(validation - mean, query - mean).mean()),
            )
            rules[key] = dict(rank=rank, shared=shared, residual=residual, location=location)

    consider('unfiltered', 0, 1.0, 1.0)
    for rank in (4, 16, 64):
        for shared, residual in ((1.0, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 1.0)):
            consider(f'pc{rank}_shared{shared:g}_residual{residual:g}', rank, shared, residual)
    selected = select_rule(ledger)
    rule = rules[selected]
    selected_basis = basis[: rule['rank']]
    fit = dict(
        genes=np.array(panel),
        center=center,
        scale=scale,
        basis=selected_basis,
        shared=rule['shared'],
        residual=rule['residual'],
        offset=centers[rule['location']] - mean,
        **params,
    )
    np.savez_compressed(work / 'fit.npz', **fit)
    np.savez_compressed(
        work / 'project.npz',
        targets=np.array(held),
        genes=np.array(panel),
        selected=infer(fit, qx),
        shrunk_slope=apply(params, qx),
        receiving_mean=mean,
        receiving_median=med,
    )
    dump(
        results / (PREFIX + '_validation.json.gz'),
        dict(
            selected=selected,
            rule=rule,
            validation=ledger,
            salt=SALT,
            excluded=len(used),
            eligible=len(reserve(source_targets, genes, used, len(source_targets))),
            held=held,
            panel=panel,
            development=train_names,
            validation_targets=valid_names,
            plan_sha256=file_hash(Path(__file__).resolve().parents[1] / 'docs' / (PREFIX + '_plan.md')),
            input_sha256={
                f: file_hash(training / f)
                for f in ('source.npz', 'expanded_fit.npz', 'validation.npz', 'development.npz')
            },
            project_sha256=file_hash(work / 'project.npz'),
            fit_sha256=file_hash(work / 'fit.npz'),
            source_sha256=file_hash(work / 'source.npz'),
            split_sha256=file_hash(work / 'split.json.gz'),
        ),
    )
    print(
        'Validation',
        selected,
        ledger[selected],
        ledger['unfiltered_mean'],
        len(held),
        len(panel),
        flush=True,
    )


def infer(fit, donor):
    filtered = (
        filter_signature(
            donor, fit['center'], fit['scale'], fit['basis'], fit['shared'], fit['residual']
        )
        if fit['basis'].shape[0]
        else donor
    )
    return (apply(fit, filtered) + fit['offset']).astype(np.float32)


def freeze(work, upstream, results):
    v = load(results / (PREFIX + '_validation.json.gz'))
    for file, key in (
        ('project.npz', 'project_sha256'),
        ('split.json.gz', 'split_sha256'),
        ('source.npz', 'source_sha256'),
    ):
        if file_hash(work / file) != v[key]:
            raise ValueError('Changed project calibration or roster')
    reference = work / 'liu.npz'
    ledger = results / (PREFIX + '_liu.json.gz')
    forecast(work, work / 'split.json.gz', upstream, reference, ledger, work / 'panel.npz')
    with np.load(work / 'project.npz') as p, np.load(reference) as f:
        names, genes = p['targets'].tolist(), p['genes'].tolist()
        if names != v['held'] or genes != v['panel'] or names != f['targets'].tolist():
            raise ValueError('Unmatched forecast axes')
        lookup = {g: i for i, g in enumerate(f['genes'].tolist())}
        cols = [lookup[g] for g in genes]
        arrays = {k: p[k] for k in ('selected', 'shrunk_slope', 'receiving_mean', 'receiving_median')}
        arrays.update(
            unchanged=np.zeros(len(genes)),
            tuned_liu=f['tuned_bilinear'][:, cols],
            published_liu=f['liu_bilinear'][:, cols],
            scaled_donor=f['donor_scaled'][:, cols],
        )
        arrays['previous_blend'] = (0.5 * arrays['shrunk_slope'] + 0.5 * arrays['tuned_liu']).astype(
            np.float32
        )
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError('Invalid registered forecast')
        np.savez_compressed(work / 'bank.npz', targets=np.array(names), genes=np.array(genes), **arrays)
    dump(
        results / (PREFIX + '_frozen.json.gz'),
        dict(
            bank_sha256=file_hash(work / 'bank.npz'),
            validator_sha256=file_hash(results / (PREFIX + '_validation.json.gz')),
            reference_sha256=file_hash(reference),
            reference_ledger_sha256=file_hash(ledger),
            selected_rule=v['rule'],
            selected=v['selected'],
            arrays_sha256={k: sha256(a.tobytes()).hexdigest() for k, a in arrays.items()},
        ),
    )
    print('Frozen bank', file_hash(work / 'bank.npz'), flush=True)


def score(atlas, work, results):
    seal = load(results / (PREFIX + '_frozen.json.gz'))
    if file_hash(work / 'bank.npz') != seal['bank_sha256']:
        raise ValueError('Changed sealed bank')
    with np.load(work / 'bank.npz') as bank:
        names, genes = bank['targets'].tolist(), bank['genes'].tolist()
        # The Feng final table is opened only after every held forecast has been made and verified.
        actual = feng(atlas, 'GenomeWideScreen', names, genes)
        save(work / 'observed.npz', names, genes, actual)
        rows = np.isfinite(actual).sum(1) >= 100
        cols = np.isfinite(actual[rows]).all(0)
        y = actual[rows][:, cols].astype(float)
        if len(y) < 3 or cols.sum() < 100:
            raise ValueError('Too few covered interventions or downstream genes')
        center = bank['receiving_mean'][cols]
        errors, stats, loo, scores = {}, {}, {}, {}
        for key in seal['arrays_sha256']:
            query = np.broadcast_to(bank[key], (len(names), len(genes)))[rows][:, cols].astype(float)
            errors[key] = np.abs(y - query).mean(1)
            stats[key], loo[key] = identity_statistic(y - center, query - center)
            scores[key] = dict(mae=float(errors[key].mean()), association=stats[key])
    draws = np.random.default_rng(300111).integers(len(y), size=(20000, len(y)))
    paired = {}
    for key in scores:
        diff = errors[key] - errors['selected']
        boot = diff[draws].mean(1)
        delta = stats['selected'] - stats[key]
        jack = loo['selected'] - loo[key]
        se = np.sqrt((len(y) - 1) / len(y) * np.sum((jack - jack.mean()) ** 2))
        paired[key] = dict(
            mae_gain=float(diff.mean()),
            mae_ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
            association_gain=delta,
            association_ci95=(delta + np.array([-1, 1]) * norm.ppf(0.975) * se).tolist(),
            mae_controlled_lower=float(np.quantile(boot, 0.05 / 8)),
            association_controlled_lower=float(delta - norm.ppf(1 - 0.05 / 8) * se),
        )
    passed = all(
        paired[k]['mae_controlled_lower'] > 0 and paired[k]['association_controlled_lower'] > 0
        for k in PRIMARY
    )
    dump(
        results / (PREFIX + '_scores.json.gz'),
        dict(
            scores=scores,
            paired=paired,
            superiority=passed,
            primary=PRIMARY,
            held=len(names),
            measured=int(rows.sum()),
            readouts=int(cols.sum()),
            targets=np.array(names)[rows].tolist(),
            dropped=np.array(genes)[~cols].tolist(),
            bank_sha256=seal['bank_sha256'],
            observation_sha256=file_hash(work / 'observed.npz'),
        ),
    )
    print('Final', len(y), int(cols.sum()), scores, 'superiority', passed, flush=True)


def named(fit_path, validation, atlas, target, requested):
    record = load(validation)
    if file_hash(fit_path) != record['fit_sha256']:
        raise ValueError('Parameters differ from the sealed transfer model')
    with np.load(fit_path, allow_pickle=False) as fit:
        genes = fit['genes'].tolist()
        readouts = genes if not requested else requested
        if len(set(readouts)) != len(readouts) or not set(readouts).issubset(genes):
            raise ValueError('Requested RNA must be unique and present on the fitted panel')
        donor = nour(atlas, [target], genes)
        if not np.isfinite(donor).all():
            raise ValueError('Missing uniquely aligned KOLF donor profile')
        estimate = infer(fit, donor)[0]
    ix = {g: i for i, g in enumerate(genes)}
    return dict(
        target=target,
        selected=record['selected'],
        receiver='Feng genome-wide iPSC',
        source='KOLF2.1J',
        unit='mean covariate-adjusted expression residual',
        values={g: float(estimate[ix[g]]) for g in readouts},
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    for name, fields in (
        ('prepare', ('atlas', 'training', 'work', 'results')),
        ('freeze', ('work', 'upstream', 'results')),
        ('score', ('atlas', 'work', 'results')),
    ):
        child = sub.add_parser(name)
        for field in fields:
            child.add_argument(field, type=Path)
    query = sub.add_parser('predict')
    for key in ('fit_path', 'validation', 'atlas'):
        query.add_argument(key, type=Path)
    query.add_argument('target')
    query.add_argument('--gene', action='append', dest='requested')
    options = vars(cli.parse_args())
    stage = options.pop('stage')
    if stage == 'predict':
        print(json.dumps(named(**options), allow_nan=False))
    else:
        {'prepare': prepare, 'freeze': freeze, 'score': score}[stage](**options)
