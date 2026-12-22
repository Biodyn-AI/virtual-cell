"""Confirm a fixed median-reference ensemble on the remaining KOLF interventions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.decomposition import PCA

from competitive_arc_reference import upstream
from competitive_crispri import dump, load
from competitive_expanded_inputs import save
from competitive_feng_blend import identity_statistic
from competitive_feng_denoise30 import exclusions
from competitive_feng_expand30 import measured_positions, predict
from competitive_median import file_hash
from competitive_pluripotent_inputs import feng, nour

PREFIX = 'competitive_feng_median30'
PARENT = 'competitive_feng_expand30'
PRIMARY = ('receiving_median', 'mean_blend', 'tuned_liu', 'median_liu')


def median_reference(prediction, mean, median):
    return (prediction - mean + median).astype(np.float32)


def remaining(source, genes, used):
    unique = {target for target, count in Counter(source).items() if count == 1}
    return sorted(unique.intersection(genes) - used)


def freeze(atlas, liu_dir, pilot, work, results, portable_only=False):
    work.mkdir(parents=True, exist_ok=True)
    roster = load(results / (PARENT + '_roster.json.gz'))
    sealed = load(results / (PARENT + '_frozen.json.gz'))
    selection = load(results / (PARENT + '_validation.json.gz'))
    liu_selection = load(results / (PARENT + '_liu_expanded.json.gz'))['best']['tuned_bilinear']['settings']
    if liu_selection != {'alpha': 100.0, 'components': 10}:
        raise ValueError('The registered Liu settings differ from the sealed pilot')
    used, _, _ = exclusions(results)
    used.update(load(results / 'competitive_feng_denoise30_validation.json.gz')['held'])
    used.update(roster['held'])
    with np.load(pilot / 'expanded/source.npz') as bank:
        genes = bank['genes'].tolist()
        donor_names = bank['targets'].tolist()
        donor = pd.DataFrame(bank['effect'], index=donor_names, columns=genes)
    if donor_names != roster['train'] + roster['validation'] + roster['held']:
        raise ValueError('Pilot donor axes differ')
    targets = remaining(load(atlas / 'nour_meta.json')['perts'], genes, used)
    if len(targets) != 401 or set(targets).intersection(donor_names):
        raise ValueError('Expected the untouched remainder of the pilot donor catalogue')
    panel = [g for g in roster['panel'] if g not in targets]
    source = nour(atlas, targets, genes)
    with np.load(pilot / 'expanded/development.npz') as prior:
        if prior['targets'].tolist() != roster['train'] or prior['genes'].tolist() != genes:
            raise ValueError('Original development inputs differ')
        receiving = pd.DataFrame(prior['effect'], index=roster['train'], columns=genes)
    if (
        file_hash(pilot / 'bank.npz') != sealed['bank_sha256']
        or file_hash(pilot / 'fit.npz') != selection['fit_sha256']
    ):
        raise ValueError('The parent bank or fit changed')
    with np.load(pilot / 'bank.npz') as prior, np.load(pilot / 'fit.npz') as fit:
        if fit['genes'].tolist() != roster['panel'] or prior['genes'].tolist() != roster['panel']:
            raise ValueError('Frozen gene axes differ')
        index = measured_positions(roster['panel'], panel)
        query = source[:, measured_positions(genes, roster['panel'])]
        source_center, slopes = fit['source_center'][index], fit['slope'][index]
        slope = predict(fit, query, add_program=False)[:, index]
        mean = prior['receiving_mean'][index]
        median = prior['receiving_median'][index]
        direct = (mean + selection['direct_gain'] * (query[:, index] - fit['source_center'][index])).astype(
            np.float32
        )
        pilot_reference = prior['tuned_liu']

    # Reuse the author's pilot coordinates. Transform final donor samples without refitting the embedding.
    linear = upstream(liu_dir, 'linear')
    frames = {'KOLF': donor, 'Feng': receiving}
    embedding = linear.perturbation_embedding(frames, 'Feng', n_components=10)
    pca = PCA(n_components=10, random_state=0)
    original = pca.fit_transform(donor.to_numpy(dtype=float))
    np.testing.assert_allclose(original, embedding.to_numpy(), atol=1e-9, rtol=1e-9)
    added = pd.DataFrame(pca.transform(source.astype(float)), index=targets, columns=embedding.columns)
    extended = pd.concat([embedding, added])
    historical = roster['held']
    forecasts = linear.linear_from_other_screens(
        frames, 'Feng', roster['train'], historical + targets, extended, k_gene=10, alpha=100.0
    )
    restored = forecasts.loc[historical, roster['panel']].to_numpy(dtype=np.float32)
    np.testing.assert_allclose(restored, pilot_reference, atol=1e-8, rtol=1e-6)
    liu = forecasts.loc[targets, panel].to_numpy(dtype=np.float32)
    blend = (0.5 * slope + 0.5 * liu).astype(np.float32)
    arrays = dict(
        median_blend=median_reference(blend, mean, median),
        mean_blend=blend,
        tuned_liu=liu,
        median_liu=median_reference(liu, mean, median),
        diagonal=slope,
        median_diagonal=median_reference(slope, mean, median),
        scaled_donor=direct,
        receiving_mean=mean,
        receiving_median=median,
        unchanged=np.zeros_like(mean),
    )
    if portable_only:
        # Export the authors' fixed bilinear map into the same coordinate system as the portable slope.
        # The original PCA fit-transform coordinates must be retained for pilot interventions.
        y = linear._training_matrix(receiving, roster['train'])
        a = linear.gene_embedding(y, genes, 10).to_numpy(dtype=float)
        k, intercept = linear._solve_bilinear_ridge(
            y, a, embedding.loc[roster['train']].to_numpy().T, 100.0
        )
        panel_indices = measured_positions(genes, panel)
        parameters = dict(
            donor_axis=np.asarray(genes),
            genes=np.asarray(panel),
            panel_indices=np.array(panel_indices),
            source_center=source_center,
            receiving_center=mean,
            receiving_median=median,
            slope=slopes,
            projection=pca.components_,
            projected_mean=pca.mean_ @ pca.components_.T,
            pilot_targets=np.asarray(donor_names),
            pilot_embedding=embedding.to_numpy(),
            liu_weights=(a @ k)[panel_indices],
            liu_intercept=intercept[panel_indices],
        )
        preserved = load(results / (PREFIX + '_frozen.json.gz'))
        if file_hash(work / 'bank.npz') != preserved['bank_sha256']:
            raise ValueError('Portable export needs the original sealed forecast bank')
        with np.load(work / 'bank.npz') as original_bank:
            predicted = apply_fit(parameters, targets, source)
            np.testing.assert_array_equal(predicted, original_bank['median_blend'])
        np.savez_compressed(work / 'portable.npz', **parameters)
        dump(
            results / (PREFIX + '_portable.json.gz'),
            dict(
                fit_sha256=file_hash(work / 'portable.npz'),
                bank_sha256=preserved['bank_sha256'],
                targets_verified=len(targets),
                genes_verified=len(panel),
            ),
        )
        return
    np.savez_compressed(work / 'bank.npz', targets=targets, genes=panel, **arrays)
    dump(
        results / (PREFIX + '_frozen.json.gz'),
        dict(
            bank_sha256=file_hash(work / 'bank.npz'),
            parent_sha256=sealed['bank_sha256'],
            methods=list(arrays),
            targets=targets,
            genes=panel,
            excluded=len(used),
            training=2642,
            original_validation=150,
            parent_largest_absolute_liu_difference=float(np.abs(restored - pilot_reference).max()),
            plan_sha256=file_hash(Path(__file__).resolve().parents[1] / 'docs' / (PREFIX + '_plan.md')),
        ),
    )
    print('Sealed', len(targets), len(panel), file_hash(work / 'bank.npz'), flush=True)


def apply_fit(fit, targets, donor):
    features = donor.astype(float)
    coordinates = features @ fit['projection'].T - fit['projected_mean']
    known = {name: i for i, name in enumerate(fit['pilot_targets'].tolist())}
    for row, name in enumerate(targets):
        if name in known:
            coordinates[row] = fit['pilot_embedding'][known[name]]
    liu = (fit['liu_weights'] @ coordinates.T + fit['liu_intercept'][:, None]).T.astype(np.float32)
    diagonal = (
        fit['receiving_center'] + (features[:, fit['panel_indices']] - fit['source_center']) * fit['slope']
    ).astype(np.float32)
    return median_reference(0.5 * diagonal + 0.5 * liu, fit['receiving_center'], fit['receiving_median'])


def predict_named(atlas, model, receipt, target, genes):
    if file_hash(model) != load(receipt)['fit_sha256']:
        raise ValueError('The portable model differs from its verified release')
    with np.load(model) as fit:
        output = fit['genes'].tolist()
        source = nour(atlas, [target], fit['donor_axis'].tolist())
        if not np.isfinite(source).all():
            raise ValueError('Expected a complete uniquely observed KOLF donor signature')
        estimate = apply_fit(fit, [target], source)[0]
    selected = output if not genes else genes
    if len(set(selected)) != len(selected) or not set(selected) <= set(output):
        raise ValueError('Readouts must be unique members of the calibrated panel')
    return dict(
        target=target,
        source='KOLF2.1J',
        recipient='Feng genome-wide iPSC',
        unit='mean covariate-adjusted expression residual',
        training_interventions=2642,
        values={g: float(estimate[i]) for g, i in zip(selected, measured_positions(output, selected))},
    )


def score(atlas, work, results):
    record = load(results / (PREFIX + '_frozen.json.gz'))
    if file_hash(work / 'bank.npz') != record['bank_sha256']:
        raise ValueError('The registered forecast bank changed')
    with np.load(work / 'bank.npz') as bank:
        targets = bank['targets'].tolist()
        genes = bank['genes'].tolist()
        observed = feng(atlas, 'GenomeWideScreen', targets, genes)
        save(work / 'observed.npz', targets, genes, observed)
        rows = np.isfinite(observed).sum(1) >= 100
        cols = np.isfinite(observed[rows]).all(0)
        truth = observed[rows][:, cols].astype(float)
        center = bank['receiving_mean'][cols]
        if len(truth) < 3 or len(center) < 100:
            raise ValueError('Insufficient common outcomes')
        errors, jackknife, metrics = {}, {}, {}
        for method in record['methods']:
            complete = np.broadcast_to(bank[method], (len(targets), len(genes)))[:, cols].astype(float)
            prediction = complete[rows]
            errors[method] = abs(truth - prediction).mean(1)
            association, jackknife[method] = identity_statistic(truth - center, prediction - center)
            centered, _ = identity_statistic(truth - center, prediction - complete.mean(0))
            metrics[method] = dict(
                mae=float(errors[method].mean()), association=association, centered=centered
            )
    draws = np.random.default_rng(300113).integers(len(truth), size=(20000, len(truth)))
    paired = {}
    for method in record['methods']:
        difference = errors[method] - errors['median_blend']
        bootstrap = difference[draws].mean(1)
        jack = jackknife['median_blend'] - jackknife[method]
        gain = metrics['median_blend']['association'] - metrics[method]['association']
        se = np.sqrt((len(truth) - 1) / len(truth) * np.sum((jack - jack.mean()) ** 2))
        paired[method] = dict(
            mae_gain=float(difference.mean()),
            association_gain=gain,
            mae_ci95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            association_ci95=(gain + norm.ppf(0.975) * se * np.array([-1, 1])).tolist(),
            mae_lower=float(np.quantile(bootstrap, 0.05 / 8)),
            association_lower=float(gain - norm.ppf(1 - 0.05 / 8) * se),
        )
    passed = all(paired[k]['mae_lower'] > 0 and paired[k]['association_lower'] > 0 for k in PRIMARY)
    dump(
        results / (PREFIX + '_scores.json.gz'),
        dict(
            metrics=metrics,
            paired=paired,
            selected_superior=passed,
            targets=np.array(targets)[rows].tolist(),
            missing=np.array(targets)[~rows].tolist(),
            readouts=int(cols.sum()),
            dropped_genes=np.array(genes)[~cols].tolist(),
            bank_sha256=record['bank_sha256'],
            observation_sha256=file_hash(work / 'observed.npz'),
        ),
    )
    print('Measured', len(truth), len(center), 'superior', passed, metrics, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    for stage, args in (
        ('freeze', ('atlas', 'liu_dir', 'pilot', 'work', 'results')),
        ('export', ('atlas', 'liu_dir', 'pilot', 'work', 'results')),
        ('score', ('atlas', 'work', 'results')),
    ):
        parser = sub.add_parser(stage)
        for arg in args:
            parser.add_argument(arg, type=Path)
    query = sub.add_parser('predict')
    for key in ('atlas', 'model', 'receipt'):
        query.add_argument(key, type=Path)
    query.add_argument('target')
    query.add_argument('--gene', action='append', dest='genes')
    opts = vars(cli.parse_args())
    fn = opts.pop('stage')
    if fn == 'export':
        freeze(**opts, portable_only=True)
    elif fn == 'predict':
        print(json.dumps(predict_named(**opts), allow_nan=False))
    else:
        {'freeze': freeze, 'score': score}[fn](**opts)
