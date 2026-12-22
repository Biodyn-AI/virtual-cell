"""Estimate which 2,3-DPG states contribute to a storage assay using study-level validation."""

import json
from itertools import product
from pathlib import Path

import numpy as np
from repeat_erythrocyte_dpg import TURNOVER, mechanistic

FRACTIONS = (0, 0.25, 0.5, 0.75, 1)
DAYS = [0, 1, 3, 7, 14, 28]


def population_rate(panels):
    """Average study medians so that large cohorts cannot determine the population rate."""
    return float(
        np.mean(
            [
                np.median(np.log(rows[:, 4]) / (rows[:, 2] - rows[:, 1]))
                for rows in panels.values()
            ]
        )
    )


def blend(individual, horizon, prior_rate, weight):
    return np.exp(weight * np.log(individual) + (1 - weight) * horizon * prior_rate)


def curves(folder):
    states = []
    for turnover in TURNOVER:
        record = json.loads((folder / f"readout_{turnover:g}.json").read_text())
        assert record["total_agreement"] < 1e-6 and record["multiplier"] == turnover
        all_species = np.array([record["states"][str(day)] for day in DAYS])
        free = all_species[:, record["free_index"]]
        states.append((free, all_species.sum(axis=1) - free))
    return {
        f: np.array([free + f * bound for free, bound in states]) for f in FRACTIONS
    }


def native_forecasts(physical_curves, prefix):
    return {
        f: mechanistic(curve, DAYS, prefix, TURNOVER, 1)
        for f, curve in physical_curves.items()
    }


def select(panels, predictions):
    """Choose one setting by holding out a whole study, recomputing its prior from the others."""
    losses = {}
    for frac, weight in product(next(iter(predictions.values())).keys(), FRACTIONS):
        by_site = []
        for site, rows in panels.items():
            prior = population_rate({k: p for k, p in panels.items() if k != site})
            pred = blend(
                predictions[site][frac], rows[:, 2] - rows[:, 1], prior, weight
            )
            by_site.append(np.mean(np.abs(pred - rows[:, 4])))
        losses[frac, weight] = float(np.mean(by_site))
    return min(losses, key=lambda x: (losses[x], -x[1], -x[0])), losses


def historical_panels(study):
    outputs = json.loads((study / "scores.json").read_text())
    prefix = json.loads((study / "prefixes.json").read_text())
    singapore = json.loads((study / "historical_selection.json").read_text())["windows"]
    panels = {"Singapore": np.array(singapore)}
    for site, scores in outputs["sites"].items():
        units = [u for u in scores["by_unit"] if u["quantified"]]
        panels[site] = np.array([prefix[u["id"]] + [u["target"]] for u in units])
    return panels


def early_rate_ratio(prefix):
    a, b, c, r = np.asarray(prefix).T
    return np.exp(np.log(r) * (c - b) / (b - a))


def historical_review(study, folder):
    panels = historical_panels(study)
    bank = curves(folder)
    native = {s: native_forecasts(bank, r[:, :4]) for s, r in panels.items()}
    early = {s: {1: early_rate_ratio(r[:, :4])} for s, r in panels.items()}
    previous = json.loads((study / "scores.json").read_text())["sites"]
    output = {}
    for held, rows in panels.items():
        training = {s: r for s, r in panels.items() if s != held}
        prior = population_rate(training)
        horizon = rows[:, 2] - rows[:, 1]
        scores = {}
        for label, inputs in (("native", native), ("early_rate", early)):
            setting, losses = select(training, {s: inputs[s] for s in training})
            pred = blend(inputs[held][setting[0]], horizon, prior, setting[1])
            err = np.abs(pred - rows[:, 4])
            all_methods = {}
            for frac, weight in product(inputs[held], FRACTIONS):
                x = blend(inputs[held][frac], horizon, prior, weight)
                all_methods[f"{frac}/{weight}"] = float(np.mean(np.abs(x - rows[:, 4])))
            scores[label] = {
                "selected": setting,
                "MAE": float(err.mean()),
                "training_losses": {f"{f}/{w}": e for (f, w), e in losses.items()},
                "all_held_MAEs": all_methods,
            }
            if held in previous:
                per_unit = previous[held]["by_unit"]
                np.testing.assert_allclose(
                    native[held][1], [u["project"] for u in per_unit], rtol=0, atol=1e-8
                )
                delta = (
                    np.abs(rows[:, 4] - np.array([u["rival"] for u in per_unit])) - err
                )
                rng = np.random.default_rng(6614)
                boot = rng.choice(delta, size=(10000, len(delta))).mean(axis=1)
                scores[label]["vs_previous_strongest_conditional"] = [
                    float(delta.mean()),
                    *np.quantile(boot, [0.025, 0.975]).tolist(),
                ]
        output[held] = scores
    for label, ref in (("native", native), ("early_rate", early)):
        setting, losses = select(panels, ref)
        output[f"full_selection_{label}"] = {
            "setting": setting,
            "equal_source_MAE": losses[setting],
            "prior_rate": population_rate(panels),
        }
    (folder / "historical_readout.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    return output


if __name__ == "__main__":
    import sys

    historical_review(*map(Path, sys.argv[1:]))
