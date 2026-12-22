"""Score the fixed cell-line-selected procedure at both primary-cell laboratories."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_drug_data import digest, write_json
from repeat_drug_sequential import crossed_gain
from repeat_drug_tabicl_score import assess


def score(folder):
    frozen = json.loads((folder / "forecast_seal.json").read_text())
    if digest(folder / "forecasts.npz") != frozen["forecasts"]:
        raise ValueError("Frozen AML forecasts changed")
    selection = json.loads((folder / "selected_procedure.json").read_text())
    candidate = selection["selected"]
    summary = {}
    with (
        np.load(folder / "forecasts.npz") as bank,
        np.load(folder / "truth.npz") as ground,
    ):
        if not np.array_equal(bank["registry_index"], ground["registry_index"]):
            raise ValueError("Patient dose row mismatch")
        predictors = bank["names"].tolist()
        for site in np.unique(bank["site"]):
            q = bank["site"] == site
            keep = q & np.isfinite(ground["actual"])
            pred = bank["values"][:, keep]
            y, f, d = ground["actual"][keep], bank["family"][keep], bank["drug"][keep]
            report = assess(
                predictors,
                pred,
                y,
                f,
                d,
                candidate=candidate,
                original_names=predictors[:48],
            )
            i = predictors.index(candidate)
            sequence = crossed_gain(pred, y, f, d, i, 0.05 / (5 * 6))
            if sequence["lower_one_sided"] > 0:
                sequence = crossed_gain(pred, y, f, d, i, 0.05 / (5 * 6), 30000)
            # Retain exact ranked scores and signed differences for named controls; only
            # primary uncertainty reselects an alternative across the entire field.
            benchmark = [
                "log_linear",
                "curve_fit_4pl",
                "robust_stack",
                "tabicl_direct_mean",
                min(
                    [
                        k
                        for k in predictors
                        if k.startswith(
                            ("xgboost_", "lightgbm_", "catboost_", "three_engine_")
                        )
                    ],
                    key=lambda k: report["mae"][k],
                ),
            ]
            report["named_comparisons"] = {
                k: crossed_gain(pred[[i, predictors.index(k)]], y, f, d, 0, 0.0125)
                for k in benchmark
                if k != candidate
            }
            report["rank"] = 1 + sum(
                v < report["mae"][candidate] for v in report["mae"].values()
            )
            report["missing_held_centers"] = int(q.sum() - keep.sum())
            report["sequential"] = sequence
            summary[str(site)] = report
    write_json(
        folder / "scores.json",
        {
            "selected": candidate,
            "sites": summary,
            "raw_output_sha256": digest(folder / "truth.npz"),
            "forecasts_sha256": frozen["forecasts"],
        },
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("folder", type=Path)
    score(arg.parse_args().folder)
