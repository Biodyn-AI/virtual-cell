"""Fit historical dose-response curves without receiving an endpoint from the held acquisition."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit

from lineage_clock import load, save
from rb_growth_gate_score import balanced


def monotone(values):
    # Keep block sums and original block sizes: iterative pairs must retain dose weights.
    blocks = []
    for value in values:
        blocks.append((value, 1))
        while len(blocks) >= 2:
            left, nl = blocks[-2]
            right, nr = blocks[-1]
            if left / nl >= right / nr:
                break
            blocks[-2:] = [(left + right, nl + nr)]
    return [total / n for total, n in blocks for _ in range(n)]


def smooth_hill(doses, response):
    x, y = np.log(doses), np.asarray(response)
    if np.ptp(y) < 1e-8:
        return np.full(len(y), y.mean())
    # Center on the observed log-dose range. A nonnegative amplitude and slope
    # constrain the fitted response to be nonincreasing at all concentrations.
    spread = np.ptp(y)
    bounds = ([min(y) - spread, 0.0, min(x) - 2, 0.1], [max(y) + spread, 4 * spread, max(x) + 2, 8.0])

    def curve(parameters):
        top, amplitude, midpoint, hill = parameters
        return top - amplitude * expit((x - midpoint) * hill)

    start = [max(y), spread, np.median(x), 1.0]
    fit = least_squares(lambda p: curve(p) - y, start, bounds=bounds, max_nfev=2000)
    if not fit.success:
        raise ValueError("Historical Hill fit did not converge")
    return curve(fit.x)


def evaluate(rows):
    by_drug = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        by_drug[row["drug"]][row["screen"]][row["dose"]] = row["observed"]
    scored = []
    for drug, screens in sorted(by_drug.items()):
        for target, outcomes in sorted(screens.items()):
            donors = [out for s, out in screens.items() if s != target]
            doses = sorted(outcomes)
            averages = [mean(out[dose] for out in donors) for dose in doses]
            constrained = monotone(averages)
            smooth = smooth_hill(doses, averages)
            for dose, average, projected, hill in zip(doses, averages, constrained, smooth):
                scored.append(
                    dict(
                        screen=target,
                        drug=drug,
                        dose=dose,
                        observed=outcomes[dose],
                        predictions=dict(peers=average, monotone=projected, hill=float(hill)),
                    )
                )
    return dict(
        all=balanced(scored),
        rows=scored,
        by_screen={
            s: balanced([r for r in scored if r["screen"] == s]) for s in sorted({r["screen"] for r in rows})
        },
        by_drug={d: balanced([r for r in scored if r["drug"] == d]) for d in sorted(by_drug)},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scores", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    scores = load(args.scores)
    grids = {h: evaluate(g["rows"]) for h, g in scores["grids"].items()}
    save(args.output, dict(grids=grids, operators=evaluate(scores["independent_72h"]["rows"])))
