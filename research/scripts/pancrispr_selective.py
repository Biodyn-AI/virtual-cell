"""Measure recovery of low-prevalence dependencies among 100 nominated nonlandmark genes."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from organoid_trplet import digest
from organoid_trplet_score import axis_map
from organoid_weke_score import paired
from pancrispr_landmark_data import STUDY
from pancrispr_matched_library import SECOND


def hit_rates(p, y, include, count=100):
    hits = []
    for predicted, observed in zip(p, y):
        use = np.flatnonzero(include & np.isfinite(observed))
        if len(use) < count:
            raise ValueError("Insufficient eligible measured targets")
        picked = use[np.argsort(predicted[use], kind="stable")[:count]]
        hits.append((observed[picked] < -0.5).mean())
    return np.array(hits)


def evaluate(root, cohort):
    study = root / "analyses" / cohort
    primary = root / "analyses" / STUDY
    with (
        np.load(primary / "history.npz") as h,
        np.load(study / "global_forecasts.npz") as pred,
        np.load(study / "held.npz") as outcomes,
    ):
        if (
            digest(study / "global_forecasts.npz")
            != json.loads((study / "global_seal.json").read_text())["forecast_sha256"]
            or digest(study / "held.npz")
            != json.loads((study / "held_receipt.json").read_text())["sha256"]
        ):
            raise ValueError("Frozen data changed")
        np.testing.assert_array_equal(pred["ids"], outcomes["ids"])
        np.testing.assert_array_equal(pred["genes"], outcomes["genes"])
        hist = h["train_y"][:, axis_map(h["targets"], pred["genes"])]
        prevalence = (hist < -0.5).sum(0) / np.isfinite(hist).sum(0)
        y = outcomes["observed"]
        names = pred["methods"]
        budgets = pred["budgets"]
        forecasts = pred["forecasts"]
        draws = np.random.default_rng(81572).integers(0, len(y), (10000, len(y)))
        report = {}
        for cutoff in (0.1, 0.25, 0.5):
            include = prevalence <= cutoff
            rates = {
                name: hit_rates(p, y, include) for name, p in zip(names, forecasts)
            }
            rates["historic_frequency"] = hit_rates(
                np.broadcast_to(-prevalence, y.shape), y, include
            )
            comparisons = {}
            for label, comparison, candidate in [
                ("historical", names[budgets == "historical"], "project"),
                ("matched_library", names, "control_fitted"),
            ]:
                rivals = [n for n in comparison if n != candidate] + [
                    "historic_frequency"
                ]
                best = max(rivals, key=lambda n: rates[n].mean())
                comparisons[label] = dict(
                    candidate=candidate,
                    best=best,
                    precision=float(rates[candidate].mean()),
                    rival_precision=float(rates[best].mean()),
                    rank=int(
                        1
                        + sum(rates[n].mean() > rates[candidate].mean() for n in rivals)
                    ),
                    paired_gain=paired(
                        -rates[candidate], np.stack([-rates[n] for n in rivals]), draws
                    ),
                )
            report[str(cutoff)] = dict(
                eligible_targets=int(include.sum()),
                comparisons=comparisons,
                per_patient={k: v.tolist() for k, v in rates.items()},
            )
    (study / "selective_scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    with threadpool_limits(3):
        root = parser.parse_args().root
        for cohort in (STUDY, SECOND):
            evaluate(root, cohort)
