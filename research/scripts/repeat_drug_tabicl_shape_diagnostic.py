"""Explore which observed response shapes distinguish direct and Hill-residual foundation forecasts."""

import argparse
from pathlib import Path

import numpy as np
from repeat_drug_data import write_json
from repeat_drug_tabicl_data import PANELS
from repeat_drug_tabicl_score import assess


def donor_mean(values, families, selected):
    units = np.unique(families[selected])
    return float(
        np.mean([values[selected & (families == unit)].mean() for unit in units])
    )


def check(root):
    out = root / "tabicl"
    pieces = {}
    for panel in PANELS:
        with (
            np.load(out / panel / "combined.npz") as z,
            np.load(out / panel / "scored_truth.npz") as truth,
            np.load(out / panel / "inputs.npz") as inp,
            np.load(out / "boosting" / (panel + ".npz")) as extra,
        ):
            for site in np.unique(z["site"]):
                use = (z["site"] == site) & ~z["historical"]
                parts = (
                    np.r_[z["values"][:, use], extra["values"][:, use]],
                    truth["actual"][use],
                    z["family"][use],
                    z["drug"][use],
                    inp["test_X"][use, 5:9],
                    inp["test_X"][use, 10],
                )
                pieces.setdefault(site, []).append(parts)
            names = z["names"].tolist() + extra["names"].tolist()
    report = {}
    for site, parts in pieces.items():
        pred = np.concatenate([p[0] for p in parts], 1)
        y, f, d, x, hill = [np.concatenate([p[j] for p in parts]) for j in range(1, 6)]
        masks = {
            "all": np.ones(len(y), bool),
            "neighbors_rise_by_more_than_.05": np.max(np.diff(x), axis=1) > 0.05,
            "no_rise_above_.05": np.max(np.diff(x), axis=1) <= 0.05,
            "endpoint_decline_below_.10": x[:, 0] - x[:, -1] < 0.10,
            "endpoint_decline_at_least_.10": x[:, 0] - x[:, -1] >= 0.10,
            "bounded_above_one_or_below_zero": np.any((x > 1) | (x < 0), axis=1),
            "all_inputs_between_zero_and_one": np.all((x >= 0) & (x <= 1), axis=1),
        }
        a = pred[names.index("tabicl_direct_median")]
        b = pred[names.index("tabicl_hill_median")]
        ctx = {}
        for tag, k in masks.items():
            fs = np.unique(f[k])
            ctx[tag] = {
                "donors": len(fs),
                "curves": int(k.sum()),
                "difference_MAE_hill_minus_direct": donor_mean(
                    abs(b - y) - abs(a - y), f, k
                ),
                "direct_bias": donor_mean(a - y, f, k),
                "hill_residual_model_bias": donor_mean(b - y, f, k),
                "unadjusted_hill_bias": donor_mean(hill - y, f, k),
                "mean_prediction_change_from_direct": donor_mean(b - a, f, k),
            }
        ranks = {}
        external = names[:48] + names[55:]
        for candidate in ["tabicl_direct_median", "tabicl_hill_median"]:
            info = assess(
                names, pred, y, f, d, candidate=candidate, original_names=external
            )
            ranks[candidate] = {
                "contenders": len(external),
                "best_conventional": info["original"],
            }
        report[site] = {
            "observed_curve_strata": ctx,
            "independently_reselected_conventional": ranks,
        }
    write_json(out / "shape_diagnostic.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    check(p.parse_args().root)
