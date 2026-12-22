"""Forecast H1 population-average RNA by the median of similar training interventions."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load


def normalized(signature):
    lengths = np.linalg.norm(signature, axis=1, keepdims=True)
    return np.divide(signature, lengths, out=np.zeros_like(signature), where=lengths > 0)


def local_forecast(training, means, query, neighbors, weight):
    """Use equal contributions among nearby donors and fall back on the global gene median."""
    center = np.nanmedian(means, axis=0)
    predicted = np.tile(center, (len(query), 1))
    if weight:
        similarity = normalized(query) @ normalized(training).T
        for row in np.flatnonzero(np.linalg.norm(query, axis=1) > 0):
            nearest = np.argsort(-similarity[row], kind='stable')[:neighbors]
            predicted[row] += weight * (np.nanmedian(means[nearest], axis=0) - center)
    return predicted


def retention_forecast(training_means, training_columns, control, forecast, output_columns):
    ratios = training_means[np.arange(len(training_columns)), training_columns] / np.maximum(
        control[training_columns], 1e-10
    )
    predicted = forecast.copy()
    predicted[np.arange(len(output_columns)), output_columns] = control[output_columns] * np.clip(
        np.median(ratios), 0, 1
    )
    return predicted


def predict_median(model, target):
    """Return absolute mean H1 expression for the released quantitative model."""
    genes = model['genes'].tolist()
    if target not in genes:
        raise ValueError(f'{target} is outside the H1 gene panel')
    column = genes.index(target)
    estimate = model['median'].copy()
    estimate[column] = model['control'][column] * float(model['retention'])
    return estimate


def directions(delta, model):
    scale = model['gain'] * model['radius']
    return np.divide(delta - model['center'], scale, out=np.zeros(delta.shape, np.float32), where=scale > 0)


def learning_inputs(archive):
    from competitive_amplitude import measured
    from competitive_arc_reference import read_splits
    from competitive_arc_reference_kolf import add_donors
    from competitive_arc_reference_predict import predict

    reg = load(archive / 'raw/axis.json.gz')
    splits = read_splits(archive / 'raw')
    train, validation, test = [sorted(splits[k]) for k in ('Training', 'Validation', 'Test')]
    genes = reg['genes']
    raw = add_donors(archive / 'raw', archive / 'subsets', reg['targets'], genes)
    names = train + validation + test
    rows = [reg['targets'].index(t) for t in names]
    with np.load(archive / 'outputs/tail_model.npz') as donor:
        projected = predict(donor, {k: v[rows] for k, v in raw.items()}, names)
        signature = directions(projected['delta'], donor)
        control = donor['control']
    observed, _ = measured(archive / 'raw/official_train_means.npz', train, genes)
    y_val, _ = measured(archive / 'raw/official_validation_means.npz', validation, genes)
    return genes, train, validation, test, signature, control, observed, y_val


def freeze(archive, work, output):
    genes, train, validation, test, signature, control, observed, y_val = learning_inputs(archive)
    index = {gene: i for i, gene in enumerate(genes)}
    columns = [index[t] for t in train]
    downstream = observed.copy()
    downstream[np.arange(len(train)), columns] = np.nan
    n, m = len(train), len(validation)
    asking = [index[t] for t in validation + test]
    ledger, forecasts = {}, {}
    for k, weight in [(0, 0.0)] + [(k, w) for w in (0.25, 0.5, 1.0) for k in (5, 15, 40)]:
        key = f'neighbors{k}_weight{weight:g}'
        forecast = local_forecast(signature[:n], downstream, signature[n:], k, weight)
        forecast = retention_forecast(observed, columns, control, forecast, asking)
        ledger[key] = float(np.abs(y_val - forecast[:m]).mean())
        forecasts[key] = forecast[m:].astype(np.float32)
    chosen = min(ledger, key=ledger.get)
    portable = work / 'median_fit.npz'
    center = np.nanmedian(downstream, axis=0)
    retained = np.clip(
        np.median(observed[np.arange(n), columns] / np.maximum(control[columns], 1e-10)), 0, 1
    )
    fitted = dict(genes=np.array(genes), median=center, control=control, rule=chosen, retention=retained)
    if chosen == 'neighbors0_weight0':
        reproduced = np.array([predict_median(fitted, t) for t in test], dtype=np.float32)
        if not np.array_equal(reproduced, forecasts[chosen]):
            raise ValueError('Released quantitative model did not reproduce sealed forecasts')
    else:
        fitted.update(signature=signature[:n], training=observed, targets=np.array(train))
    np.savez_compressed(portable, **fitted)
    preselection = work / 'median_forecasts.npz'
    np.savez_compressed(
        preselection,
        genes=np.array(genes),
        targets=np.array(test),
        selected=forecasts[chosen],
        median_with_direct=forecasts['neighbors0_weight0'],
        median=np.nanmedian(downstream, axis=0),
        control=control,
    )
    dump(
        output / 'competitive_median_frozen.json.gz',
        dict(
            selected=chosen,
            validation_mae=ledger,
            model_sha256=file_hash(portable),
            predictions_sha256=file_hash(preselection),
        ),
    )
    print(chosen, ledger, flush=True)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(archive, work, output, experiment='median'):
    from competitive_amplitude import measured
    from competitive_arc_reference_kolf import ranks

    seal = load(output / f'competitive_{experiment}_frozen.json.gz')
    bank = work / f'{experiment}_forecasts.npz'
    if file_hash(bank) != seal['predictions_sha256']:
        raise ValueError('Frozen forecasts changed')
    with np.load(bank) as arrays, np.load(archive / 'outputs/quantitative.npz') as liu:
        genes, targets = arrays['genes'].tolist(), arrays['targets'].tolist()
        observed, truth = measured(archive / 'raw/official_test_means.npz', targets, genes)
        control = arrays['control']
        if targets != liu['test_targets'].tolist() or genes != liu['genes'].tolist():
            raise ValueError('Comparator axes differ')
        predictions = {k: arrays[k] for k in ('selected', 'median_with_direct', 'median', 'control')}
        predictions['calibrated_liu'] = np.maximum(0, control + liu['test_liu'])
    scores, errors = {}, {}
    columns = [genes.index(t) for t in targets]
    for name, pred in predictions.items():
        pred = np.broadcast_to(pred, observed.shape)
        absolute = np.abs(pred - observed)
        direct = absolute[np.arange(len(targets)), columns]
        errors[name] = absolute.mean(axis=1)
        scores[name] = dict(
            mae=float(errors[name].mean()),
            downstream_mae=float((absolute.sum(axis=1) - direct).mean() / (len(genes) - 1)),
            direct_mae=float(direct.mean()),
            pds=float(ranks(truth, pred - control, targets, genes).mean()),
            by_target_mae=errors[name].tolist(),
        )
    rng = np.random.default_rng(61128)
    drawn = rng.integers(len(targets), size=(10000, len(targets)))
    paired = {}
    for name, error in errors.items():
        improvement = error - errors['selected']
        paired[name] = dict(
            error_reduction=float(improvement.mean()),
            interval=np.quantile(improvement[drawn].mean(axis=1), [0.025, 0.975]).tolist(),
            improved_targets=int((improvement > 0).sum()),
        )
    dump(
        output / f'competitive_{experiment}_scores.json.gz',
        dict(
            targets=targets,
            selected=seal['selected'],
            scores=scores,
            paired=paired,
            forecast_sha256=seal['predictions_sha256'],
        ),
    )
    print({k: v['mae'] for k, v in scores.items()}, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    for key in ('archive', 'work', 'output'):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    (freeze if args.stage == 'freeze' else score)(args.archive, args.work, args.output)
