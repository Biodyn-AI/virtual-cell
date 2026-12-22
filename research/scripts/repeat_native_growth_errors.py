"""Describe held colony and imaging date errors from the already issued forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from repeat_native_growth_fit import KEYS, PANELS, panel


def field_reference(early, late):
    cols = ["acquisition", "line", "physical_group", "field", "condition"]
    both = early.query("hour == 24").merge(
        late.query("hour == 36"), on=cols, how="outer", validate="one_to_one",
        indicator=True, suffixes=("_early", "_late")
    )
    if not both._merge.eq("both").all() or set(both.field) != {1, 2}:
        raise ValueError("Unpaired original fields at 24 and 36 hours")
    both["delta"] = np.log2((both.count_late + 1) / (both.count_early + 1))
    out = {}
    for condition, rows in both.groupby("condition"):
        native = rows.pivot(index=cols[:3], columns="field", values=["delta", "count_late"])
        if native.isna().any().any():
            raise ValueError("Original well lacks its second field")
        out[condition] = {
            "wells": len(native),
            "mean_absolute_field_difference_log2": float(abs(native.delta[1] - native.delta[2]).mean()),
            "mean_absolute_field_difference_count36": float(abs(native.count_late[1] - native.count_late[2]).mean()),
        }
    return out


def signed_errors(forecasts, observed):
    return {"forecast_mean": float(forecasts.mean()),
            "signed_error": float((forecasts - observed).mean()),
            "mae": float(abs(forecasts - observed).mean())}


def review(stage, source):
    scores = json.loads((stage / "scores.json").read_text())
    early = pd.read_csv(stage / "early_wells.csv", dtype={k: str for k in KEYS})
    late = pd.read_csv(source / "late_counts.csv", dtype={k: str for k in KEYS})
    g = early.merge(late, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if not g._merge.eq("both").all() or not g.hour.eq(36).all():
        raise ValueError("Unpaired measured outcome and issued forecast")
    out = {"joint_sha256": scores["joint_sha256"], "late_sha256": scores["late_sha256"],
           "scope": "Post-release description of issued forecasts. No model selection or refit.",
           "panels": {}, "Leiden_fields": field_reference(
               pd.read_csv(source / "leiden_early_fields.csv"),
               pd.read_csv(source / "leiden_late_fields.csv")
           )}
    with np.load(stage / "forecasts.npz") as bank:
        ids = pd.Index(bank["group_id"])
        all_names = bank["names"].tolist()
        for name in PANELS:
            group = panel(g, name).copy()
            rows = ids.get_indexer(group.group_id)
            if (rows < 0).any():
                raise ValueError("Unissued group")
            scored = scores["panels"][name]
            nominees = [scored["log2"]["nominee"], scored["historical_nominee"]["log2"]["nominee"]]
            methods = [*nominees, scored["log2"]["strongest_other"], "hourly/empirical/hold",
                       "hourly/empirical/endpoint_12", "hourly/adaptive/without_capacity",
                       "hourly/adaptive/without_peer_capacity", "hourly/adaptive/without_bias"]
            for method in dict.fromkeys(methods):
                group[method] = bank["values"][all_names.index(method), rows]
            for earlier, later in [(0, 12), (12, 24), (24, 36)]:
                later_count = group["count"] if later == 36 else group[f"count{later}"]
                group[f"change_{earlier}_{later}"] = np.log2((later_count + 1) / (group[f"count{earlier}"] + 1))
            changes = ["change_0_12", "change_12_24", "change_24_36"]
            def summarize(rows):
                return {"groups": len(rows), **{k: float(rows[k].mean()) for k in changes},
                        "models": {k: signed_errors(rows[k].to_numpy(), rows.change_24_36.to_numpy()) for k in methods}}
            out["panels"][name] = {
                "specimens": group[["group_id", "count0", "count12", "count24", "count", *changes, *dict.fromkeys(methods)]].to_dict("records"),
                "by_date": {date: summarize(v) for date, v in group.groupby("acquisition")},
                "overall": summarize(group),
                "declines_at_least_25_percent": int((group["count"] <= .75 * group.count24).sum()),
            }
    (stage / "diagnostics/physical_errors.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("source", type=Path)
    p = cli.parse_args()
    review(p.stage, p.source)
