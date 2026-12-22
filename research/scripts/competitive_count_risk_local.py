"""Test forecast uncertainty when completed peer-line count series are available."""

import argparse
from pathlib import Path
import numpy as np

from competitive_count_risk import (
    THRESHOLD,
    average_precision,
    calibrate,
    forecasts,
    inputs,
    records,
    spread,
)
from competitive_crispri import dump, load


def other_lines(rows, held):
    return [r for r in rows if r.get('line', r['plate']) != held]


def combined_forecast(grid, point, historical, local):
    # Equal masses represent equal reference sources regardless of the number of wells collected.
    levels = (np.arange(501) + 0.5) / 501
    group = []
    for bank in (historical, local):
        residual = np.quantile(bank['standardized'], levels)
        group.append(point[:, None] + (bank['floor'] + spread(grid))[:, None] * residual)
    pooled = np.column_stack(group)
    lo, hi = np.quantile(pooled, [0.1, 0.9], axis=1)
    return point, lo, hi, np.mean(pooled < THRESHOLD, axis=1)


def evaluate(results):
    historical = load(results / 'competitive_count_risk_frozen.json.gz')
    output = {}
    for origin, target in [('Texas_hold', 'UCSF'), ('Manchester', 'Warsaw')]:
        rows = records(results, target)
        lines = sorted({r.get('line', r['plate']) for r in rows})
        output[target] = {}
        for h in (24, 48):
            all_scores = {}
            by_line = {}
            for line in lines:
                wanted = [r for r in rows if r.get('line', r['plate']) == line and r['horizon'] == h]
                peer = [r for r in other_lines(rows, line) if r['horizon'] == h]
                if not wanted or not peer:
                    continue
                x, y, _ = inputs(wanted, h)
                px, py, _ = inputs(peer, h)
                by_line[line] = dict(
                    n=len(y),
                    peer_rows=len(py),
                    peer_lines=sorted({r.get('line', r['plate']) for r in peer}),
                )
                for name in ('recent', 'consensus'):
                    predict = (lambda g: g[:, 0]) if name == 'recent' else (lambda g: np.median(g, axis=1))
                    point = predict(x)
                    local = calibrate(px, py, predict(px))
                    old = historical[origin][str(h)][name]
                    protocols = dict(
                        historical=forecasts(x, old, True, point),
                        local=forecasts(x, local, True, point),
                        equally_mixed=combined_forecast(x, point, old, local),
                    )
                    for kind, (mu, lo, hi, probability) in protocols.items():
                        all_scores.setdefault(name + '_' + kind, []).append(
                            np.column_stack((y, mu, lo, hi, probability))
                        )
            summary = {}
            for k, values in all_scores.items():
                y, mu, lo, hi, p = np.concatenate(values).T
                event = y < THRESHOLD
                width = hi - lo
                summary[k] = dict(
                    n=len(y),
                    events=int(event.sum()),
                    mae=float(np.abs(y - mu).mean()),
                    coverage=float(np.mean((y >= lo) & (y <= hi))),
                    width=float(width.mean()),
                    interval_score=float(
                        np.mean(width + 10 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0)))
                    ),
                    brier=float(np.mean((event - p) ** 2)),
                    average_precision=average_precision(event, p),
                )
            output[target][str(h)] = dict(by_line=by_line, scores=summary)
    dump(results / 'competitive_count_risk_local.json.gz', output)
    for name, group in output.items():
        for h, g in group.items():
            print(name, h, {k: round(v['coverage'], 3) for k, v in g['scores'].items()})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('results', type=Path)
    evaluate(cli.parse_args().results)
