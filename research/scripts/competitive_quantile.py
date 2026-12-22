"""Learn quantitative RNA effects by fitting the conditional median in H1 training targets."""

import argparse
from pathlib import Path
import numpy as np

from competitive_crispri import dump
from competitive_median import file_hash, learning_inputs, retention_forecast, score


def weighted_slope(x, residual, penalty):
    """Minimize |residual - slope * x| plus a zero-centered absolute slope penalty."""
    x = np.broadcast_to(x, residual.shape)
    good = np.isfinite(residual) & np.isfinite(x) & (x != 0)
    ratio = np.divide(residual, x, out=np.zeros_like(residual), where=good)
    weight = np.where(good, np.abs(x), 0.0)
    # One observation at zero with the given weight implements the penalty exactly.
    ratio = np.vstack([ratio, np.zeros(ratio.shape[1])])
    weight = np.vstack([weight, penalty * weight.sum(axis=0)])
    order = np.argsort(ratio, axis=0, kind='stable')
    cumulative = np.take_along_axis(weight, order, axis=0).cumsum(axis=0)
    midpoint = np.argmax(cumulative >= cumulative[-1] / 2.0, axis=0)
    return ratio[order[midpoint, np.arange(len(midpoint))], np.arange(len(midpoint))]


def fit_slopes(means, signal, breadth, family, penalty):
    intercept = np.nanmedian(means, axis=0)
    signed = np.zeros_like(intercept)
    common = np.zeros_like(intercept)
    # Whole-array sorting would retain millions of indices at once. Gene blocks are independent.
    for lo in range(0, len(intercept), 384):
        sl = slice(lo, lo + 384)
        x, y = signal[:, sl], means[:, sl]
        for _ in range(6):
            if family in ('signed', 'both'):
                signed[sl] = weighted_slope(x, y - intercept[sl] - breadth * common[sl], penalty)
            if family in ('breadth', 'both'):
                common[sl] = weighted_slope(breadth, y - intercept[sl] - x * signed[sl], penalty)
            intercept[sl] = np.nanmedian(y - x * signed[sl] - breadth * common[sl], axis=0)
    return intercept, signed, common


def intensity(signatures, location, scale):
    rms = np.sqrt(np.mean(np.square(signatures, dtype=float), axis=1, keepdims=True))
    return np.clip((rms - location) / max(float(scale), 1e-8), -5.0, 5.0)


def render(fitted, signature, target_columns):
    breadth = intensity(signature, fitted['location'], fitted['scale'])
    conditional = fitted['intercept'] + fitted['signed'] * signature + fitted['common'] * breadth
    means = np.maximum(0.0, fitted['center'] + float(fitted['gain']) * (conditional - fitted['center']))
    means[np.arange(len(means)), target_columns] = fitted['control'][target_columns] * float(
        fitted['retention']
    )
    return means.astype(np.float32)


def freeze(archive, work, output):
    genes, train, validation, test, signatures, control, observed, val_y = learning_inputs(archive)
    n, v = len(train), len(validation)
    index = {name: j for j, name in enumerate(genes)}
    columns = [index[t] for t in train]
    asking = [index[t] for t in validation + test]
    y = observed.copy()
    y[np.arange(n), columns] = np.nan
    center = np.nanmedian(y, axis=0)
    train_rms = np.sqrt(np.mean(np.square(signatures[:n], dtype=float), axis=1))
    location = np.median(train_rms)
    scale = np.median(np.abs(train_rms - location))
    breadth = intensity(signatures[:n], location, scale)
    retention = np.clip(
        np.median(observed[np.arange(n), columns] / np.maximum(control[columns], 1e-10)), 0.0, 1.0
    )
    baseline = np.broadcast_to(center, (v + len(test), len(genes))).copy()
    baseline = retention_forecast(observed, columns, control, baseline, asking).astype(np.float32)
    best = dict(
        genes=np.array(genes),
        control=control,
        center=center,
        location=location,
        scale=scale,
        retention=retention,
        intercept=center,
        signed=np.zeros_like(center),
        common=np.zeros_like(center),
        gain=0.0,
    )
    selected = 'median_with_direct'
    ledger = {selected: float(np.abs(baseline[:v] - val_y).mean())}
    for family in ('signed', 'breadth', 'both'):
        for penalty in (0.05, 0.15):
            intercept, signed, common = fit_slopes(y, signatures[:n], breadth, family, penalty)
            for gain in (0.5, 1.0):
                name = f'{family}_penalty{penalty:g}_gain{gain:g}'
                fitted = dict(best, intercept=intercept, signed=signed, common=common, gain=gain)
                pred = render(fitted, signatures[n : n + v], asking[:v])
                ledger[name] = float(np.abs(pred - val_y).mean())
                if ledger[name] < ledger[selected]:
                    selected, best = name, fitted
    final = render(best, signatures[n + v :], asking[v:])
    portable = work / 'quantile_fit.npz'
    np.savez_compressed(portable, **best, selected=selected)
    bank = work / 'quantile_forecasts.npz'
    np.savez_compressed(
        bank,
        selected=final,
        targets=np.array(test),
        genes=np.array(genes),
        median=center,
        median_with_direct=baseline[v:],
        control=control,
    )
    dump(
        output / 'competitive_quantile_frozen.json.gz',
        dict(
            selected=selected,
            validation_mae=ledger,
            model_sha256=file_hash(portable),
            predictions_sha256=file_hash(bank),
        ),
    )
    print(selected, ledger, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    for key in ('archive', 'work', 'output'):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    if args.stage == 'freeze':
        freeze(args.archive, args.work, args.output)
    else:
        score(args.archive, args.work, args.output, 'quantile')
