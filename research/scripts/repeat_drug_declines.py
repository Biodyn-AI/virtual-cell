"""Audit whether frozen 48-hour object-count forecasts detect subsequent sharp declines."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_drug_dynamics_data import FIELDS, file_sha


def breakdown(past, forecast, actual, threshold):
    yes = actual <= threshold
    called = forecast <= threshold
    true_positive = int((yes & called).sum())
    return dict(
        observed=len(actual),
        true=int(yes.sum()),
        called=int(called.sum()),
        true_positive=true_positive,
        missed=int((yes & ~called).sum()),
        false_positive=int((~yes & called).sum()),
        recall=true_positive / int(yes.sum()) if yes.any() else None,
        precision=true_positive / int(called.sum()) if called.any() else None,
        previously_growing_declines=int((yes & (past > 0)).sum()),
        mean_signed_error_on_declines=(
            float(np.mean(forecast[yes] - actual[yes])) if yes.any() else None
        ),
        mae_on_declines=(
            float(np.mean(abs(forecast[yes] - actual[yes]))) if yes.any() else None
        ),
        mean_signed_error_elsewhere=(
            float(np.mean(forecast[~yes] - actual[~yes])) if (~yes).any() else None
        ),
    )


def audit(root):
    sealed = json.loads((root / "joint_release.json").read_text())
    truth = root / "truth_48.npz"
    if (
        file_sha(truth) != sealed["truth"]["48"]
        or file_sha(root / "chronos_primary_seal.json") != sealed["time_series_freeze"]
    ):
        raise ValueError("Joint chronological release changed")
    path = root / "forecasts_48_expanded.npz"
    if (
        file_sha(path)
        != json.loads((root / "chronos_primary_seal.json").read_text())["parts"][
            path.name
        ]
    ):
        raise ValueError("Forecast bank changed")
    nom = json.loads((root / "development/choice.json").read_text())["selected"]
    with (
        np.load(path) as fit,
        np.load(truth) as targets,
        np.load(root / "prefix_48.npz") as x,
    ):
        for k in FIELDS:
            if not np.array_equal(fit[k], targets[k]) or not np.array_equal(
                fit[k], x[k]
            ):
                raise ValueError("Different cells or doses")
        past = x["prefix"][:, -1] - x["prefix"][:, 4]
        names = fit["names"].tolist()
        y = targets["actual"]
        out = {}
        for site in np.unique(x["site"]):
            if site == "Meyer":
                continue
            base = (x["site"] == site) & (x["dose"] > 0) & np.isfinite(y)
            if not base.any():
                continue
            panels = {}
            for cut in (0.75, 0.5):
                threshold = np.log2(cut)
                pred = {
                    k: breakdown(past[base], p[base], y[base], threshold)
                    for k, p in zip(names, fit["values"])
                }
                event = base & (y <= threshold)
                panels[str(cut)] = dict(
                    nominee=pred[nom],
                    candidate=nom,
                    all_methods=pred,
                    unique_event_plates=len(set(x["plate"][event])),
                    unique_event_drugs=len(set(x["drug"][event])),
                    event_wells=x["well"][event].tolist(),
                )
            out[site] = panels
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(audit(a.root), indent=2, allow_nan=False) + "\n")
