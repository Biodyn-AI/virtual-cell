"""Predict a substantial count or confluence decline from prefix-only growth forecasts."""

import argparse
import json
from pathlib import Path
import numpy as np

from competitive_crispri import dump, load
from competitive_median import file_hash

RATES = ('w8', 'w16', 'w24', 'dip')
THRESHOLD = np.log2(0.8)


def spread(values):
    lower, upper = np.quantile(values, [0.25, 0.75], axis=1)
    return upper - lower


def calibrate(values, observed, point=None):
    width = spread(values)
    floor = max(float(np.median(width)), 0.05)
    residual = observed - (np.median(values, axis=1) if point is None else point)
    return dict(
        floor=floor,
        raw=np.sort(residual).tolist(),
        standardized=np.sort(residual / (floor + width)).tolist(),
        prevalence=float(np.mean(observed < THRESHOLD)),
    )


def forecasts(values, bank, adaptive, point=None, threshold=THRESHOLD):
    point = np.median(values, axis=1) if point is None else point
    residual = np.asarray(bank['standardized' if adaptive else 'raw'])
    width = bank['floor'] + spread(values) if adaptive else np.ones_like(point)
    lo, hi = np.quantile(residual, [0.1, 0.9])
    probability = np.searchsorted(residual, (threshold - point) / width, side='left') / len(residual)
    return point, point + width * lo, point + width * hi, probability


def records(results, cohort):
    if cohort == 'Gutu':
        rows = load(results / 'competitive_counts_external.json.gz')['rows']
        selected = []
        for row in rows:
            if row['screen'] != 'Gutu' or row['start'] <= 0:
                continue
            predicted = row['forecast']
            rates = {key: predicted[name] for key, name in zip(RATES, ('r8', 'r16', 'r24', 'dip'))}
            rates['chosen'] = predicted['chosen']
            # Convert an actual 20% count decline to the source's count-plus-one coordinates.
            threshold = np.log2((0.8 * row['start'] + 1) / (row['start'] + 1))
            selected.append(dict(row, p=rates, threshold=threshold))
        return selected
    if cohort in ('Texas_hold', 'UCSF'):
        return load(results / 'competitive_counts_postchange_scores.json.gz')[cohort]['rows']
    fname = (
        'competitive_counts_capacity.json.gz'
        if cohort == 'Manchester'
        else 'competitive_counts_warsaw.json.gz'
    )
    return load(results / fname)['forecasts']


def inputs(rows, horizon):
    panel = [r for r in rows if r['horizon'] == horizon]
    rates = np.array([[r['p'][k] for k in RATES] for r in panel])
    observed = np.array([r['y'] for r in panel])
    chosen = np.array([r['p']['chosen'] for r in panel])
    if not np.isfinite(rates).all() or not np.isfinite(chosen).all() or not np.isfinite(observed).all():
        raise ValueError('Incomplete registered forecast')
    return rates, observed, chosen


def centers(grid, chosen):
    return dict(consensus=np.median(grid, axis=1), recent=grid[:, 0], DIP=grid[:, -1], previous=chosen)


def freeze(results):
    banks = {}
    for label in ('Texas_hold', 'Manchester'):
        rows = records(results, label)
        banks[label] = {}
        for h in (24, 48):
            grid, y, chosen = inputs(rows, h)
            banks[label][str(h)] = {k: calibrate(grid, y, v) for k, v in centers(grid, chosen).items()}
    dump(results / 'competitive_count_risk_frozen.json.gz', banks)


def average_precision(observed, prediction):
    # Integrate precision after each full tie group, matching non-interpolated average precision.
    if not observed.any():
        return None
    order = np.argsort(-prediction, kind='stable')
    sorted_y = observed[order]
    ties = np.r_[np.flatnonzero(np.diff(prediction[order]) != 0), len(order) - 1]
    tp = np.cumsum(sorted_y)[ties]
    return float(np.sum(np.diff(np.r_[0, tp]) * tp / (ties + 1)) / tp[-1])


def evaluate(results):
    seal = results / 'competitive_count_risk_frozen.json.gz'
    banks = load(seal)
    report = {}
    for origin, target in [('Texas_hold', 'UCSF'), ('Manchester', 'Warsaw'), ('Texas_hold', 'Gutu')]:
        rows = records(results, target)
        report[target] = {}
        for h in (24, 48):
            grid, y, chosen = inputs(rows, h)
            thresholds = np.array([r.get('threshold', THRESHOLD) for r in rows if r['horizon'] == h])
            decline = y < thresholds
            panel = {}
            for name, point in centers(grid, chosen).items():
                bank = banks[origin][str(h)][name]
                for adaptive in ((False, True) if name == 'consensus' else (False,)):
                    key = name + ('_adaptive' if adaptive else '')
                    _, lo, hi, p = forecasts(grid, bank, adaptive, point, thresholds)
                    width = hi - lo
                    penalty = 10 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
                    panel[key] = dict(
                        mae=float(np.abs(y - point).mean()),
                        coverage=float(np.mean((lo <= y) & (y <= hi))),
                        width=float(width.mean()),
                        interval_score=float(np.mean(width + penalty)),
                        average_precision=average_precision(decline, p),
                        point_order_average_precision=average_precision(decline, -point),
                        brier=float(np.mean((p - decline) ** 2)),
                    )
            prevalence = banks[origin][str(h)]['consensus']['prevalence']
            report[target][str(h)] = dict(
                n=len(y),
                events=int(decline.sum()),
                prevalence=float(decline.mean()),
                source_prevalence=prevalence,
                source_prevalence_brier=float(np.mean((prevalence - decline) ** 2)),
                models=panel,
            )
    dump(
        results / 'competitive_count_risk_scores.json.gz',
        dict(held=report, seal_sha256=file_hash(seal), threshold=float(THRESHOLD)),
    )
    for name, byh in report.items():
        for h, row in byh.items():
            print(name, h, row['n'], row['events'], row['models']['consensus_adaptive'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode', required=True)
    for stage in ('freeze', 'score'):
        parser = sub.add_parser(stage)
        parser.add_argument('results', type=Path)
    p = sub.add_parser('predict')
    p.add_argument('bank', type=Path)
    p.add_argument('--reference', choices=('Texas_hold', 'Manchester'), required=True)
    p.add_argument('--horizon', choices=(24, 48), type=int, required=True)
    p.add_argument(
        '--log2-changes',
        nargs=4,
        type=float,
        metavar=('GROWTH_8H', 'GROWTH_16H', 'GROWTH_24H', 'DIP'),
        required=True,
    )
    args = cli.parse_args()
    if args.mode == 'freeze':
        freeze(args.results)
    elif args.mode == 'score':
        evaluate(args.results)
    else:
        rates = np.asarray([args.log2_changes])
        if not np.isfinite(rates).all():
            cli.error('All four prefix forecasts must be finite')
        bank = load(args.bank)[args.reference][str(args.horizon)]['consensus']
        x, lo, hi, p = forecasts(rates, bank, True)
        print(
            json.dumps(
                dict(
                    predicted_log2_change=float(x[0]),
                    interval80=[float(lo[0]), float(hi[0])],
                    probability_of_20_percent_decline=float(p[0]),
                    reference=args.reference,
                )
            )
        )
