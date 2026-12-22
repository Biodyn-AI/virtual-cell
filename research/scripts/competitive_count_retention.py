"""Model a sustained decline as an exponentially decreasing pool plus a persistent live fraction."""

import argparse
import json
from pathlib import Path
import numpy as np

from competitive_count_risk import THRESHOLD, inputs, records
from competitive_crispri import dump, load
from competitive_median import file_hash

FRACTIONS = (0.0, 0.1, 0.25, 0.5, 0.75)


def changes(recent_rate, hours, fraction):
    """Match the observed eight-hour rate and propagate the sum of both pools."""
    recent = np.asarray(recent_rate, dtype=float)
    retained = np.broadcast_to(fraction, recent.shape)
    if np.any((retained < 0) | (retained >= 1)):
        raise ValueError('The persistent fraction must be between zero and one')
    change = recent * hours
    active = (recent < 0) & (retained > 0)
    f = retained[active]
    past_ratio = np.exp2(-8 * recent[active])
    loss = np.log((past_ratio - f) / (1.0 - f)) / 8
    change[active] = np.logaddexp(np.log(f), np.log1p(-f) - loss * hours) / np.log(2.0)
    return change


def choose_fraction(recent_rate, historical_rates):
    loss = []
    for f in FRACTIONS:
        projection = np.column_stack([changes(recent_rate, -width, f) / (-width) for width in (16, 24)])
        loss.append(np.abs(projection - historical_rates).mean(axis=1))
    return np.array(FRACTIONS)[np.argmin(loss, axis=0)]


def predict(rates, horizon, rule):
    recent = rates[:, 0]
    if rule == 'curvature' or rule == 'curvature_shrunk':
        f = choose_fraction(recent, rates[:, 1:3])
        if rule == 'curvature_shrunk':
            f = (f + 0.25) / 2.0
    else:
        f = float(rule)
    return changes(recent, horizon, f)


def freeze(results):
    rows = records(results, 'Texas_hold')
    store = {}
    for h in (24, 48):
        grid, y, _ = inputs(rows, h)
        plates = np.array([r['plate'] for r in rows if r['horizon'] == h])
        ledger = {}
        for rule in [str(f) for f in FRACTIONS] + ['curvature', 'curvature_shrunk']:
            error = np.abs(y - predict(grid / h, h, rule))
            ledger[rule] = float(np.mean([error[plates == plate].mean() for plate in np.unique(plates)]))
        store[str(h)] = dict(selected=min(ledger, key=ledger.get), training_macro_mae=ledger)
    dump(results / 'competitive_count_retention_frozen.json.gz', store)


def evaluate(results):
    seal = results / 'competitive_count_retention_frozen.json.gz'
    banks = load(seal)
    report = {}
    for target in ('UCSF', 'Gutu'):
        rows = records(results, target)
        report[target] = {}
        for h in (24, 48):
            grid, y, previous = inputs(rows, h)
            columns = [r for r in rows if r['horizon'] == h]
            threshold = np.array([r.get('threshold', THRESHOLD) for r in columns])
            methods = dict(
                selected=predict(grid / h, h, banks[str(h)]['selected']),
                recent=grid[:, 0],
                curvature=predict(grid / h, h, 'curvature'),
                DIP=grid[:, -1],
                previous=previous,
            )
            if target == 'Gutu':
                methods['direct_tree'] = np.array([r['forecast']['tree'] for r in columns])
                methods['completed_replicate'] = np.array(
                    [r.get('complete_replicate', np.nan) for r in columns]
                )
            detail = {}
            for part, use in [
                ('all', np.ones(len(y), bool)),
                ('negative_prefix', grid[:, 0] < 0),
                ('actual_decline', y < threshold),
            ]:
                summary = {}
                for name, v in methods.items():
                    valid = use & np.isfinite(v)
                    error = np.abs(v[valid] - y[valid])
                    summary[name] = dict(
                        n=int(valid.sum()), mae=float(error.mean()) if len(error) else None
                    )
                detail[part] = summary
            report[target][str(h)] = detail
    dump(
        results / 'competitive_count_retention_scores.json.gz',
        dict(frozen_sha256=file_hash(seal), held=report),
    )
    print(banks, flush=True)
    for lab, byh in report.items():
        for h, v in byh.items():
            print(lab, h, [(p, v[p]['selected']['mae'], v[p]['recent']['mae']) for p in v])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest='stage', required=True)
    for method in ('freeze', 'score'):
        subs.add_parser(method).add_argument('results', type=Path)
    p = subs.add_parser('predict')
    p.add_argument('bank', type=Path)
    p.add_argument('--horizon', type=int, required=True, choices=(24, 48))
    p.add_argument('--current-count', type=float, required=True)
    p.add_argument(
        '--log2-growth-per-day',
        nargs=3,
        type=float,
        required=True,
        metavar=('LAST_8H', 'LAST_16H', 'LAST_24H'),
    )
    a = cli.parse_args()
    if a.stage == 'freeze':
        freeze(a.results)
    elif a.stage == 'score':
        evaluate(a.results)
    else:
        rates = np.array([a.log2_growth_per_day]) / 24
        if not np.isfinite(rates).all() or not np.isfinite(a.current_count) or a.current_count <= 0:
            cli.error('Positive current count and finite historical growth rates are required')
        rule = load(a.bank)[str(a.horizon)]['selected']
        log_change = float(predict(rates, a.horizon, rule)[0])
        print(
            json.dumps(
                dict(
                    rule=rule,
                    predicted_log2_change=log_change,
                    predicted_count=float(a.current_count * 2**log_change),
                )
            )
        )
