"""Learn RNA transfer on earlier Feng perturbations, then predict a disjoint target panel."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.utils.extmath import randomized_svd

from competitive_crispri import dump, load
from competitive_expanded import coefficients
from competitive_expanded_inputs import save
from competitive_expanded_liu import forecast
from competitive_feng_blend import identity_statistic
from competitive_feng_denoise30 import exclusions
from competitive_median import file_hash
from competitive_pluripotent_inputs import feng, nour
from competitive_specificity import paired_excess
from predict_expanded_stem import apply

PREFIX = 'competitive_feng_expand30'
SALT = 'feng-expanded-20261130-v1/'
PRIMARY = ('original_slope', 'diagonal', 'scaled_donor', 'tuned_liu', 'expanded_blend')


def training_names(results):
    def prior(name):
        return load(results / ('competitive_' + name + '.json.gz'))

    union = set(prior('expanded_frozen')['development'])
    for name, key in (
        ('expanded_scores', 'targets'),
        ('pathway_scores', 'targets'),
        ('fresh_quantile_scores', 'names'),
        ('feng_blend_scores', 'targets'),
        ('feng_denoise30_scores', 'targets'),
    ):
        union.update(prior(name)[key])
    for cohort in prior('identity_scores')['cohorts']:
        union.update(cohort['targets'])
    return sorted(union)


def prepare(atlas, old_training, work, results):
    """The original Feng reader receives only previously measured, non-held identities here."""
    work.mkdir(parents=True, exist_ok=True)
    original = load(results / 'competitive_expanded_split.json')
    previous = load(results / 'competitive_feng_denoise30_validation.json.gz')
    old = load(results / 'competitive_expanded_frozen.json.gz')
    used, _, _ = exclusions(results)
    used.update(previous['held'])
    candidates = training_names(results)
    validation = old['validation']
    assert len(candidates) == 2791 and not set(candidates) & set(validation)
    genes = original['genes']
    source_catalog = load(atlas / 'nour_meta.json')['perts']
    from collections import Counter

    unique_source = {k for k, n in Counter(source_catalog).items() if n == 1}
    train = [t for t in candidates if t in unique_source]
    missing_donors = sorted(set(candidates) - set(train))
    eligible = unique_source.intersection(genes) - used
    held = sorted(eligible, key=lambda t: sha256((SALT + t).encode()).digest())[:500]
    if len(held) < 3 or set(held) & (set(train) | set(validation)):
        raise ValueError('Cannot reserve new intervention identities')
    # Extract training outcomes on their own before making any forecast for a reserved intervention.
    all_queries = train + validation + held
    x = nour(atlas, all_queries, genes)
    y = feng(atlas, 'GenomeWideScreen', train, genes)
    with np.load(old_training / 'validation.npz') as bank:
        if bank['targets'].tolist() != validation or bank['genes'].tolist() != genes:
            raise ValueError('Original Feng validation axes changed')
        v = bank['effect']
    if not np.isfinite(x).all() or np.min(np.isfinite(y).sum(axis=1)) < 100:
        raise ValueError('Missing required previously measured intervention')
    potential = set(previous['panel']) - set(all_queries)
    cols = np.isin(genes, list(potential)) & np.isfinite(y).all(0) & np.isfinite(v).all(0)
    panel = np.array(genes)[cols]
    if len(panel) < 100:
        raise ValueError('Insufficient common downstream genes')
    large = work / 'expanded'
    small = work / 'original'
    for directory, training in ((large, train), (small, old['development'])):
        directory.mkdir(exist_ok=True)
        rows = {t: i for i, t in enumerate(all_queries)}
        selected = training + validation + held
        save(directory / 'source.npz', selected, genes, x[[rows[t] for t in selected]])
        if directory == large:
            save(directory / 'development.npz', train, genes, y)
        elif not (directory / 'development.npz').exists():
            (directory / 'development.npz').symlink_to((old_training / 'development.npz').resolve())
        if not (directory / 'validation.npz').exists():
            (directory / 'validation.npz').symlink_to((old_training / 'validation.npz').resolve())
        dump(
            directory / 'split.json.gz',
            dict(genes=genes, splits=dict(development=training, validation=validation, test=held)),
        )
    np.savez_compressed(work / 'panel.npz', genes=panel)
    dump(
        results / (PREFIX + '_roster.json.gz'),
        dict(
            salt=SALT,
            excluded=len(used),
            eligible=len(eligible),
            train=train,
            missing_training_donors=missing_donors,
            validation=validation,
            held=held,
            panel=panel.tolist(),
            stage_inputs={
                k: file_hash(large / k)
                for k in ('source.npz', 'development.npz', 'validation.npz', 'split.json.gz')
            },
            original_fit_sha256=file_hash(old_training / 'expanded_fit.npz'),
            plan_sha256=file_hash(Path(__file__).resolve().parents[1] / 'docs' / (PREFIX + '_plan.md')),
        ),
    )
    print('Prepared', len(eligible), len(train), len(validation), len(held), len(panel), flush=True)


def choose(ledger, baseline):
    mae, association = ledger[baseline]
    eligible = [k for k, (error, info) in ledger.items() if error <= mae and info >= association]
    return min(eligible, key=lambda k: (ledger[k][0], -ledger[k][1], k != baseline, k))


def program_loadings(standardized, basis, residual):
    factors = standardized @ basis.T
    return np.linalg.lstsq(factors, residual - residual.mean(0), rcond=None)[0]


def predict(fit, x, add_program=True):
    delta = x - fit['source_center']
    direct = fit['receiving_center'] + delta * fit['slope']
    if add_program:
        direct = direct + ((delta / fit['scale']) @ fit['basis'].T) @ fit['loadings']
    return direct.astype(np.float32)


def estimate(old_training, work, results):
    reg = load(results / (PREFIX + '_roster.json.gz'))
    large = work / 'expanded'
    for k, h in reg['stage_inputs'].items():
        if file_hash(large / k) != h:
            raise ValueError('Registered intermediate changed')
    with (
        np.load(large / 'source.npz') as d,
        np.load(large / 'development.npz') as a,
        np.load(large / 'validation.npz') as b,
    ):
        genes = d['genes'].tolist()
        indices = {g: i for i, g in enumerate(genes)}
        cols = [indices[g] for g in reg['panel']]
        if d['targets'].tolist() != reg['train'] + reg['validation'] + reg['held']:
            raise ValueError('Registered intervention order changed')
        x = d['effect'][:, cols].astype(float)
        y = a['effect'][:, cols].astype(float)
        v = b['effect'][:, cols].astype(float)
        with np.load(old_training / 'expanded_fit.npz') as old:
            if (
                old['genes'].tolist() != genes
                or file_hash(old_training / 'expanded_fit.npz') != reg['original_fit_sha256']
            ):
                raise ValueError('Original transfer fit changed')
            old_slope = apply(old, d['effect'][-len(reg['held']) :])[:, cols]
    tx, vx, qx = np.split(x, [len(y), len(y) + len(v)])
    mx = tx.mean(0)
    my = y.mean(0)
    xc = tx - mx
    dv = vx - mx

    def assess(pred):
        return float(abs(pred - v).mean(axis=1).mean()), float(paired_excess(v - my, pred - my).mean())

    global_gain = max(0.0, float(np.sum(xc * (y - my)) / np.sum(xc * xc)))
    slopes = {'scaled_donor': np.full_like(mx, global_gain)}
    for strength in (10, 100, 1000):
        slope = coefficients(tx, y, strength)
        for gain in (0.5, 1.0, 2.0):
            key = f'gene{strength}_gain{gain:g}'
            slopes[key] = slope * gain
    table = {k: assess(my + dv * slope) for k, slope in slopes.items()}
    diagonal = choose(table, 'scaled_donor')
    slope = slopes[diagonal]
    scale = tx.std(0)
    scale = np.maximum(scale, np.median(scale[scale > 0]))
    standardized = xc / scale
    _, _, axes = randomized_svd(standardized, n_components=64, n_iter=7, random_state=1443)
    residual = y - (my + xc * slope)
    ledger = {'diagonal': table[diagonal]}
    projectors = {'diagonal': (axes[:0], np.empty((0, len(mx))))}
    direct_val = my + dv * slope
    for k in (4, 16, 64):
        basis = axes[:k]
        weights = program_loadings(standardized, basis, residual)
        effect = ((dv / scale) @ basis.T) @ weights
        for gain in (0.25, 0.5, 1.0):
            key = f'pc{k}_gain{gain:g}'
            ledger[key] = assess(direct_val + gain * effect)
            projectors[key] = (basis, gain * weights)
    chosen = choose(ledger, 'diagonal')
    basis, weights = projectors[chosen]
    fit = dict(
        genes=np.asarray(reg['panel']),
        source_center=mx,
        receiving_center=my,
        slope=slope,
        scale=scale,
        basis=basis,
        loadings=weights,
    )
    np.savez_compressed(work / 'fit.npz', **fit)
    np.savez_compressed(
        work / 'project.npz',
        genes=fit['genes'],
        targets=np.array(reg['held']),
        selected=predict(fit, qx),
        diagonal=(my + (qx - mx) * slope).astype(np.float32),
        original_slope=old_slope,
        scaled_donor=(my + (qx - mx) * global_gain).astype(np.float32),
        receiving_mean=my,
        receiving_median=np.median(y, axis=0),
        unchanged=np.zeros_like(my),
    )
    dump(
        results / (PREFIX + '_validation.json.gz'),
        dict(
            development_interventions=len(reg['train']),
            diagonal=diagonal,
            program=chosen,
            diagonal_metrics=table,
            program_metrics=ledger,
            direct_gain=global_gain,
            fit_sha256=file_hash(work / 'fit.npz'),
            project_sha256=file_hash(work / 'project.npz'),
            roster_sha256=file_hash(results / (PREFIX + '_roster.json.gz')),
        ),
    )
    print('Selected', diagonal, table[diagonal], chosen, ledger[chosen], flush=True)


def freeze(upstream, work, results):
    decision = load(results / (PREFIX + '_validation.json.gz'))
    if file_hash(work / 'project.npz') != decision['project_sha256']:
        raise ValueError('Project forecast changed')
    with np.load(work / 'project.npz') as p:
        arrays = {k: p[k] for k in p.files}
    seals = {}
    for name in ('original', 'expanded'):
        folder = work / name
        report = results / (PREFIX + '_liu_' + name + '.json.gz')
        forecast(
            folder, folder / 'split.json.gz', upstream, folder / 'liu.npz', report, work / 'panel.npz'
        )
        with np.load(folder / 'liu.npz') as f:
            if f['targets'].tolist() != arrays['targets'].tolist():
                raise ValueError('Published and project target axes differ')
            lookup = {g: i for i, g in enumerate(f['genes'].tolist())}
            col = [lookup[g] for g in arrays['genes']]
            liu = f['tuned_bilinear'][:, col]
            seals[name] = {
                'source': file_hash(folder / 'liu.npz'),
                'selection': load(report)['best']['tuned_bilinear'],
            }
            if name == 'expanded':
                # Public implementation and the direct benchmark here use the same development covariance.
                np.testing.assert_allclose(
                    f['donor_scaled'][:, col], arrays['scaled_donor'], rtol=1e-5, atol=1e-8
                )
                arrays['tuned_liu'] = liu
                arrays['published_liu'] = f['liu_bilinear'][:, col]
                arrays['expanded_blend'] = (0.5 * liu + 0.5 * arrays['diagonal']).astype(np.float32)
            else:
                arrays['original_tuned_liu'] = liu
                arrays['original_blend'] = (0.5 * liu + 0.5 * arrays['original_slope']).astype(
                    np.float32
                )
    np.savez_compressed(work / 'bank.npz', **arrays)
    dump(
        results / (PREFIX + '_frozen.json.gz'),
        dict(
            bank_sha256=file_hash(work / 'bank.npz'),
            sources=seals,
            validation_sha256=file_hash(results / (PREFIX + '_validation.json.gz')),
            methods=[k for k in arrays if k not in ('genes', 'targets')],
        ),
    )
    print('Frozen', file_hash(work / 'bank.npz'), flush=True)


def score(atlas, work, results):
    seal = load(results / (PREFIX + '_frozen.json.gz'))
    if file_hash(work / 'bank.npz') != seal['bank_sha256']:
        raise ValueError('Changed forecast bank')
    with np.load(work / 'bank.npz') as b:
        names = b['targets'].tolist()
        genes = b['genes'].tolist()
        raw = feng(atlas, 'GenomeWideScreen', names, genes)
        save(work / 'observed.npz', names, genes, raw)
        rows = np.isfinite(raw).sum(1) >= 100
        cols = np.isfinite(raw[rows]).all(0)
        y = raw[rows][:, cols].astype(float)
        if len(y) < 3 or cols.sum() < 100:
            raise ValueError('Insufficient eligible measurements')
        center = b['receiving_mean'][cols]
        errors, associated, leave, metrics = {}, {}, {}, {}
        for key in seal['methods']:
            pred = np.broadcast_to(b[key], (len(names), len(genes)))[rows][:, cols].astype(float)
            errors[key] = abs(y - pred).mean(1)
            associated[key], leave[key] = identity_statistic(y - center, pred - center)
            metrics[key] = dict(mae=float(errors[key].mean()), association=associated[key])
    draws = np.random.default_rng(300112).integers(len(y), size=(20000, len(y)))

    def comparison(a, b, count):
        diff = errors[b] - errors[a]
        jack = leave[a] - leave[b]
        interval = diff[draws].mean(1)
        delta = associated[a] - associated[b]
        se = np.sqrt((len(y) - 1) / len(y) * np.sum((jack - jack.mean()) ** 2))
        return dict(
            mae_gain=float(diff.mean()),
            association_gain=delta,
            mae_ci95=np.quantile(interval, [0.025, 0.975]).tolist(),
            association_ci95=(delta + norm.ppf(0.975) * se * np.array([-1, 1])).tolist(),
            mae_lower=float(np.quantile(interval, 0.05 / count)),
            association_lower=float(delta - norm.ppf(1 - 0.05 / count) * se),
        )

    pairs = {m: comparison('selected', m, 10) for m in seal['methods']}
    size = comparison('diagonal', 'original_slope', 2)
    dump(
        results / (PREFIX + '_scores.json.gz'),
        dict(
            metrics=metrics,
            paired=pairs,
            training_size=size,
            selected_superior=all(
                pairs[k]['mae_lower'] > 0 and pairs[k]['association_lower'] > 0 for k in PRIMARY
            ),
            training_size_superior=size['mae_lower'] > 0 and size['association_lower'] > 0,
            bank_sha256=seal['bank_sha256'],
            observation_sha256=file_hash(work / 'observed.npz'),
            targets=np.array(names)[rows].tolist(),
            readouts=int(cols.sum()),
            missing=np.array(names)[~rows].tolist(),
            dropped_genes=np.array(genes)[~cols].tolist(),
        ),
    )
    print('Held comparisons', len(y), int(cols.sum()), metrics, 'expanded vs original', size, flush=True)


def measured_positions(full_axis, subset):
    """The saved measurement table omits absent interventions and carries its own axis."""
    index = {name: i for i, name in enumerate(full_axis)}
    return [index[name] for name in subset]


def diagnose(work, results):
    """Post-outcome ablation of training-set size with shrinkage, gain and readouts fixed."""
    with (
        np.load(work / 'bank.npz') as bank,
        np.load(work / 'observed.npz') as observed,
        np.load(work / 'fit.npz') as fit,
    ):
        panel = bank['genes'].tolist()
        targets = bank['targets'].tolist()
        if observed['genes'].tolist() != panel or fit['genes'].tolist() != panel:
            raise ValueError('Diagnostic readout axes differ')
        rows = measured_positions(targets, observed['targets'].tolist())
        truth = observed['effect'].astype(float)
        cols = np.isfinite(truth).all(0)
        truth = truth[:, cols]
        new_center = fit['receiving_center']
        new_source_center = fit['source_center']
        new_slope = fit['slope']
        registered = bank['diagonal'][rows][:, cols]

    # Match the expanded model's regularization, amplitude and output panel in the smaller fit.
    with np.load(work / 'original/source.npz') as donor, np.load(work / 'original/development.npz') as receiver:
        positions = measured_positions(donor['genes'].tolist(), panel)
        old_y = receiver['effect'][:, positions].astype(float)
        source_positions = measured_positions(donor['targets'].tolist(), receiver['targets'].tolist() + targets)
        source = donor['effect'][source_positions][:, positions].astype(float)
        old_x, query = source[:len(old_y)], source[len(old_y):]
    old_slope = coefficients(old_x, old_y, 10)
    metrics = {}
    for center_name, center in (('old', old_y.mean(0)), ('expanded', new_center)):
        for slope_name, slope, source_center in (
            ('old', old_slope, old_x.mean(0)),
            ('expanded', new_slope, new_source_center),
        ):
            forecast = (center + (query - source_center) * slope).astype(np.float32)[rows][:, cols]
            if center_name == slope_name == 'expanded':
                np.testing.assert_array_equal(forecast, registered)
            metrics[f'{center_name}_center_{slope_name}_slope'] = dict(
                mae=float(np.abs(truth - forecast).mean(1).mean()),
                association=identity_statistic(truth - new_center[cols], forecast - new_center[cols])[0],
            )
    dump(results / (PREFIX + '_diagnostic.json.gz'), dict(
        exploratory=True, common_shrinkage=10, common_gain=1, common_genes=len(panel), metrics=metrics,
    ))


def named(model_path, receipt, atlas, target, genes, method='diagonal'):
    frozen = load(receipt)
    if file_hash(model_path) != frozen['fit_sha256']:
        raise ValueError('Model differs from the validated fit')
    with np.load(model_path) as fit:
        panel = fit['genes'].tolist()
        query = nour(atlas, [target], panel)
        if not np.isfinite(query).all():
            raise ValueError('Target lacks a complete unique KOLF signature')
        estimate = predict(fit, query, add_program=method == 'program')[0]
    readouts = panel if not genes else genes
    if len(set(readouts)) != len(readouts) or not set(readouts) <= set(panel):
        raise ValueError('Readouts must be unique members of the calibrated panel')
    ix = {g: i for i, g in enumerate(panel)}
    return dict(
        target=target,
        development_interventions=frozen['development_interventions'],
        source='KOLF2.1J',
        receiver='Feng genome-wide iPSC',
        prediction_method=method,
        unit='mean covariate-adjusted expression residual',
        diagonal=frozen['diagonal'],
        program=frozen['program'],
        values={g: float(estimate[ix[g]]) for g in readouts},
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    for name, fields in (
        ('prepare', ('atlas', 'old_training', 'work', 'results')),
        ('estimate', ('old_training', 'work', 'results')),
        ('freeze', ('upstream', 'work', 'results')),
        ('score', ('atlas', 'work', 'results')),
        ('diagnose', ('work', 'results')),
    ):
        child = sub.add_parser(name)
        for field in fields:
            child.add_argument(field, type=Path)
    query = sub.add_parser('predict')
    for key in ('model_path', 'receipt', 'atlas'):
        query.add_argument(key, type=Path)
    query.add_argument('target')
    query.add_argument('--gene', action='append', dest='genes')
    query.add_argument('--method', choices=('diagonal', 'program'), default='diagonal')
    opts = vars(cli.parse_args())
    stage = opts.pop('stage')
    if stage == 'predict':
        print(json.dumps(named(**opts), allow_nan=False))
    else:
        {'prepare': prepare, 'estimate': estimate, 'freeze': freeze, 'score': score, 'diagnose': diagnose}[stage](**opts)
