"""Calibrate a same-dose peer forecast using a receiving culture's 24 h history."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from lineage_clock import load, save
from rb_growth_gate_score import balanced


def slope(drugs):
    # Repeated dose wells are not independent training drugs.
    covariance = mean(mean(x * y for x, y in pairs) for pairs in drugs.values())
    variance = mean(mean(x * x for x, _ in pairs) for pairs in drugs.values())
    return min(1.0, max(0.0, covariance / (variance + 0.125**2)))


def forecast(rows, held_screen, held_drug):
    by_drug = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        by_drug[row["drug"]][row["screen"]][row["dose"]] = row
    donors = sorted(set(by_drug[held_drug]) - {held_screen})
    if len(donors) != 2:
        raise ValueError("Expected two distinct historical live acquisitions")
    training = defaultdict(dict)
    for drug, screens in by_drug.items():
        if drug == held_drug:
            continue
        left, right = (screens[name] for name in donors)
        differences = {dose: left[dose]["prefix"] - right[dose]["prefix"] for dose in left}
        center = median(differences.values())
        for dose, difference in differences.items():
            target = left[dose]["observed"] - right[dose]["observed"]
            for kind, feature in (("dose", difference), ("drug", center), ("pooled", (difference + center) / 2)):
                training[kind].setdefault(drug, []).append((feature, target))
    coefficients = {name: slope(drugs) for name, drugs in training.items()}
    membership = dict(training_drugs=sorted(training["pooled"]), donor_screens=donors, coefficients=coefficients)
    receiving = by_drug[held_drug][held_screen]
    historical = [by_drug[held_drug][name] for name in donors]
    prefix_gap = {
        dose: row["prefix"] - mean(h[dose]["prefix"] for h in historical) for dose, row in receiving.items()
    }
    center = median(prefix_gap.values())
    distances = [
        mean(abs(h[dose]["prefix"] - receiving[dose]["prefix"]) for dose in receiving) for h in historical
    ]
    predictions = {}
    for dose, gap in prefix_gap.items():
        historical_values = [h[dose]["observed"] for h in historical]
        base = mean(historical_values)
        pooled = (gap + center) / 2
        nearest = mean(v for delta, v in zip(distances, historical_values) if delta == min(distances))
        predictions[dose] = dict(
            peers=base,
            dose=base + gap * coefficients["dose"],
            drug=base + center * coefficients["drug"],
            pooled=base + pooled * coefficients["pooled"],
            half=base + 0.5 * pooled,
            nearest=nearest,
        )
    return predictions, membership


def evaluate(report):
    release = {}
    for horizon, grid in report["grids"].items():
        rows = grid["rows"]
        groups = sorted({(r["screen"], r["drug"]) for r in rows})
        forecasts = {group: forecast(rows, *group) for group in groups}
        scored = []
        for row in rows:
            predictions = forecasts[row["screen"], row["drug"]][0][row["dose"]]
            scored.append(
                {k: row[k] for k in ("screen", "drug", "dose", "observed", "floor", "treated")}
                | {"predictions": predictions}
            )
        release[horizon] = dict(
            all=balanced(scored),
            below=balanced([r for r in scored if r["observed"] < r["floor"]]),
            by_screen={s: balanced([r for r in scored if r["screen"] == s]) for s, _ in groups},
            by_drug={d: balanced([r for r in scored if r["drug"] == d]) for _, d in groups},
            rows=scored,
            fits={s + "|" + d: forecasts[s, d][1] for s, d in groups},
        )
    return release


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scores", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    save(args.output, evaluate(load(args.scores)))
