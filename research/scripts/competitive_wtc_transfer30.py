"""Forecast downstream WTC11 RNA changes using independent receiving libraries and external KOLF donors."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_median import file_hash
from competitive_specificity import paired_excess
from competitive_turin import TARGETS, downstream, indices

DEPTHS = ('h1_depth', 'wtc_depth')
DIRECTIONS = ((0, 1), (2, 3))
FROZEN = ('liu', 'joint', 'conditional')
TUNED = ('shared', 'kolf', 'liu_tuned', 'joint_tuned', 'conditional_tuned')
RAW = ('unchanged', 'mean', 'median') + FROZEN
SCALES = (0.25, 0.5, 1.0)
PENALTIES = (4.0, 1.0, 0.25)
GAINS = (1 / 64, 1 / 16, 1 / 4, 1.0)


def folds(targets, count):
    if len(set(targets)) != len(targets) or len(targets) < count:
        raise ValueError('A target must occur exactly once in an eligible fold roster')
    key = lambda name: sha256(('WTC-transfer-20261130/' + name).encode()).digest()
    ordered = sorted(targets, key=key)
    return [ordered[i::count] for i in range(count)]


def shared_profiles(libraries):
    """Remove disagreement in sign and take the smallest supported median across libraries."""
    if len(libraries) == 1:
        halves = [libraries[0, ::2], libraries[0, 1::2]]
        layer_medians = np.stack([np.median(half, axis=0) for half in halves])
    else:
        layer_medians = np.median(libraries, axis=1)
    lower, upper = layer_medians.min(0), layer_medians.max(0)
    stable = np.maximum(0.0, lower) + np.minimum(0.0, upper)
    average = np.mean(libraries, axis=0)
    return {'median': np.median(average, axis=0), 'mean': average.mean(0), 'stable': stable}


def donor_residuals(train, query, training_effects):
    """A missing donor feature contributes zero after centering on training rows only."""
    finite = np.isfinite(train)
    count = finite.sum(0)
    center = np.divide(
        np.where(finite, train, 0.0).sum(0), count, out=np.zeros(train.shape[1]), where=count > 0
    )

    def unit(matrix):
        values = np.where(np.isfinite(matrix) & (count > 0), matrix - center, 0.0)
        norm = np.linalg.norm(values, axis=1, keepdims=True)
        return np.divide(values, norm, out=np.zeros_like(values), where=norm > 0)

    x, q = unit(train), unit(query)
    eigen, vectors = np.linalg.eigh(x @ x.T)
    coordinates = q @ x.T @ vectors
    outputs = vectors.T @ (training_effects - training_effects.mean(0))
    return {
        'ridge_' + format(p, 'g'): (coordinates / (np.maximum(eigen, 0.0) + p)) @ outputs
        for p in PENALTIES
    }


def components(fitted_libraries, tr, query, donor, refs):
    centers = shared_profiles(fitted_libraries)
    zero = np.zeros_like(centers['median'])
    offsets = {'zero': zero}
    for scale in SCALES:
        for name, center in centers.items():
            offsets[f'{name}_{scale:g}'] = center * scale
    residuals = {'none': zero}
    residuals.update(donor_residuals(donor[tr], donor[query], fitted_libraries.mean(0)))
    for name in FROZEN:
        deviation = refs[name][query] - refs[name][tr].mean(0)
        for gain in GAINS:
            residuals[f'{name}_{gain:g}'] = deviation * gain
    return centers, offsets, residuals


def options():
    shifts = ['zero'] + [f'{center}_{s:g}' for s in SCALES for center in ('median', 'mean', 'stable')]
    basis = {'shared': [], 'kolf': ['ridge_' + format(p, 'g') for p in PENALTIES]}
    basis.update({n + '_tuned': [f'{n}_{g:g}' for g in GAINS] for n in FROZEN})
    # A dict preserves the predeclared tie preference: zero residual, then greatest
    # regularization/smallest gain, then smaller shared amplitude and the median.
    return {
        method: [(shift, resid) for resid in ['none', *terms] for shift in shifts]
        for method, terms in basis.items()
    }


def fit(targets, tr, library_pair, response, donor, refs):
    """Choose settings from disjoint training target halves and disjoint acquisition groups."""
    choices = options()
    keys = list(dict.fromkeys(pair for candidates in choices.values() for pair in candidates))
    losses = dict.fromkeys(keys, 0.0)
    index = {t: i for i, t in enumerate(targets)}
    halves = [[index[t] for t in names] for names in folds([targets[i] for i in tr], 2)]
    for source, valid in (library_pair, library_pair[::-1]):
        for training, validation in (halves, halves[::-1]):
            layers = response[source][:, training, :]
            _, offsets, residuals = components(layers, training, validation, donor, refs)
            truth = response[valid][:, validation, :].mean(0)
            # Each validation identity has equal weight even if the two folds differ by one.
            for resid, values in residuals.items():
                residual = truth - values
                for shift, location in offsets.items():
                    losses[shift, resid] += np.abs(residual - location).mean(axis=1).sum()
    return {name: min(settings, key=losses.get) for name, settings in choices.items()}


def predict(targets, tr, q, sources, response, donor, refs):
    # The two groups used for model selection are distinct library axes even in the
    # final four-library fit. Never pool training and assessment controls.
    groups = [list(sources[: len(sources) // 2]), list(sources[len(sources) // 2 :])]
    params = fit(targets, tr, groups, response, donor, refs)
    centers, offsets, residuals = components(response[sources][:, tr, :], tr, q, donor, refs)
    predictions = {
        name: np.broadcast_to(centers[name], (len(q), donor.shape[1])) for name in ('mean', 'median')
    }
    predictions.update({name: refs[name][q] for name in FROZEN})
    predictions['unchanged'] = np.zeros_like(predictions['mean'])
    for name, (offset, residual) in params.items():
        predictions[name] = np.broadcast_to(
            offsets[offset] + residuals[residual], predictions['mean'].shape
        )
    return predictions, params


def prepare(pilot, banks):
    with (
        np.load(pilot) as y,
        np.load(banks / 'donors.npz') as donor,
        np.load(banks / 'forecasts.npz') as primary,
        np.load(banks / 'secondary.npz') as conditional,
    ):
        all_names = donor['targets'].tolist()
        names = y['targets'].tolist()
        # Keep the model bank's intervention indices at inference but reorder all
        # source matrices so the internally observed targets have positions 0..57.
        targets = names + sorted(set(all_names) - set(names))
        if primary['targets'].tolist() != all_names or conditional['targets'].tolist() != all_names:
            raise ValueError('Previous frozen forecasts have different target axes')
        if (
            primary['genes'].tolist() != donor['genes'].tolist()
            or conditional['genes'].tolist() != donor['genes'].tolist()
        ):
            raise ValueError('Previous frozen forecasts have different RNA axes')
        genes = downstream(
            donor['genes'].tolist(),
            y['genes'].tolist(),
            (banks / 'feature-symbols.txt').read_text().splitlines(),
            all_names,
        )
        cols = indices(donor['genes'].tolist(), genes)
        ridx = indices(all_names, targets)
        projection = np.ix_(ridx, cols)
        refs = {k: primary[k][projection] for k in ('joint', 'liu')}
        refs['conditional'] = conditional['conditional'][projection]
        x = donor['nour'][projection]
        observed = {}
        for depth in DEPTHS:
            libraries = []
            for batch in range(1, 5):
                i = indices(y['targets_' + str(batch)].tolist(), names)
                libraries.append(
                    y[depth + '_' + str(batch)][np.ix_(i, indices(y['genes'].tolist(), genes))]
                )
            observed[depth] = np.array(libraries)
    return names, targets, genes, observed, x, refs


def freeze(pilot, banks, out, spec):
    out.mkdir(parents=True, exist_ok=True)
    names, targets, genes, observed, donor, refs = prepare(pilot, banks)
    index = {t: i for i, t in enumerate(targets)}
    train_folds = folds(names, 5)
    settings, hashes = {}, {}
    for depth in DEPTHS:
        response = observed[depth]
        cross = {
            method: np.empty((2, len(names), len(genes)), dtype=np.float32) for method in (*RAW, *TUNED)
        }
        settings[depth] = {}
        for f, held in enumerate(train_folds):
            tr = [index[t] for t in names if t not in held]
            q = [index[t] for t in held]
            for direction, source in enumerate(DIRECTIONS):
                predicted, params = predict(targets, tr, q, list(source), response, donor, refs)
                settings[depth][f'{f}_{direction}'] = params
                for method, values in predicted.items():
                    cross[method][direction, q] = values
        path = out / (depth + '_oof.npz')
        np.savez_compressed(path, targets=np.array(names), genes=np.array(genes), **cross)
        hashes[path.name] = file_hash(path)
        if depth == 'h1_depth':
            compact = out / 'portable_oof.npz'
            np.savez_compressed(
                compact,
                targets=np.array(names),
                genes=np.array(genes),
                **{k: v.mean(0) for k, v in cross.items()},
            )
            hashes[compact.name] = file_hash(compact)
            print('Sealed portable H1-depth predictions', hashes[compact.name], flush=True)
    tr = [i for i, t in enumerate(names) if t not in TARGETS]
    external, params = predict(
        targets, tr, [index[t] for t in TARGETS], list(range(4)), observed['h1_depth'], donor, refs
    )
    path = out / 'turin.npz'
    np.savez_compressed(path, targets=np.array(TARGETS), genes=np.array(genes), **external)
    hashes[path.name] = file_hash(path)
    dump(
        out / 'seal.json.gz',
        dict(
            targets=names,
            genes=len(genes),
            folds=train_folds,
            settings=settings,
            turin_settings=params,
            turin_train=[names[i] for i in tr],
            source_sha256={
                k: file_hash(banks / k)
                for k in ('donors.npz', 'forecasts.npz', 'secondary.npz', 'feature-symbols.txt')
            },
            pilot_sha256=file_hash(pilot),
            spec_sha256=file_hash(spec),
            forecast_sha256=hashes,
        ),
    )
    print('Sealed all models', len(names), len(genes), len(tr), params, flush=True)


def summarize(errors, associations, names):
    methods = list(errors)
    sampled = np.random.default_rng(53912).integers(0, len(names), (20000, len(names)))
    report = {}
    for method in methods:
        vec = errors[method]
        row = dict(
            mae=float(vec.mean()),
            matching_advantage=float(associations[method].mean()),
            per_target_mae=dict(zip(names, vec.tolist())),
        )
        for primary in ('kolf', 'shared'):
            gain = vec - errors[primary]
            row[primary + '_mae_reduction'] = dict(
                mean=float(gain.mean()),
                wins=int((gain > 0).sum()),
                interval=np.quantile(gain[sampled].mean(1), [0.025, 0.975]).tolist(),
            )
        report[method] = row
    return report


def score(pilot, banks, frozen, external_dir, out):
    seal = load(frozen / 'seal.json.gz')
    for name, expected in seal['forecast_sha256'].items():
        if file_hash(frozen / name) != expected:
            raise ValueError('Changed forecast ' + name)
    names, _, genes, responses, _, _ = prepare(pilot, banks)
    if file_hash(pilot) != seal['pilot_sha256']:
        raise ValueError('Changed original pilot')
    report = {}
    for depth, response in responses.items():
        with np.load(frozen / (depth + '_oof.npz')) as bank:
            if bank['targets'].tolist() != names or bank['genes'].tolist() != genes:
                raise ValueError('Changed axes')
            modes = {s: ({}, {}) for s in ('disjoint', 'shared_library')}
            for method in (*RAW, *TUNED):
                pred = bank[method]
                for mode, (loss, associations) in modes.items():
                    err, assoc = np.zeros(len(names)), np.zeros(len(names))
                    for d, source in enumerate(DIRECTIONS):
                        test = DIRECTIONS[1 - d] if mode == 'disjoint' else source
                        for lib in test:
                            err += np.abs(response[lib] - pred[d]).mean(1) / 4
                            for held in seal['folds']:
                                q = indices(names, held)
                                assoc[q] += paired_excess(response[lib, q], pred[d, q]) / 4
                    loss[method], associations[method] = err, assoc
        report[depth] = {s: summarize(err, assoc, names) for s, (err, assoc) in modes.items()}
    with np.load(frozen / 'turin.npz') as bank:
        for study in ('turin', 'turin_primed'):
            with np.load(external_dir / (study + '.npz')) as obs:
                truth = obs['effect'][
                    np.ix_(
                        indices(obs['targets'].tolist(), list(TARGETS)),
                        indices(obs['genes'].tolist(), genes),
                    )
                ]
            errors, associations = {}, {}
            for method in (*RAW, *TUNED):
                pred = bank[method]
                errors[method] = np.abs(truth - pred).mean(1)
                associations[method] = paired_excess(truth, pred)
            report[study] = summarize(errors, associations, TARGETS)
    best = {
        k: min((n for n in rows if n != 'kolf'), key=lambda n: rows[n]['mae'])
        for k, rows in [('pilot', report['h1_depth']['disjoint']), ('turin', report['turin'])]
    }
    p = report['h1_depth']['disjoint'][best['pilot']]['kolf_mae_reduction']
    t = report['turin'][best['turin']]['kolf_mae_reduction']
    dump(
        out,
        dict(
            scores=report,
            strongest_alternatives=best,
            superiority=bool(p['interval'][0] > 0 and t['mean'] > 0 and t['wins'] >= 4),
            seal_sha256=file_hash(frozen / 'seal.json.gz'),
            external_sha256={
                k: file_hash(external_dir / (k + '.npz')) for k in ('turin', 'turin_primed')
            },
        ),
    )
    print('Scored', best, p, t, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    for stage, fields in [
        ('freeze', ('pilot', 'banks', 'out', 'spec')),
        ('score', ('pilot', 'banks', 'frozen', 'external_dir', 'out')),
    ]:
        cmd = sub.add_parser(stage)
        for field in fields:
            cmd.add_argument(field, type=Path)
    args = vars(cli.parse_args())
    {'freeze': freeze, 'score': score}[args.pop('stage')](**args)
