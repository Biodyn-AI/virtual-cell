"""Compare post-release clock-only fits against the preserved F42 predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_hspc_sister_clock import losses
from repeat_hspc_sister_seal import validate
from repeat_hspc_sister_source import sha
from repeat_morphology_mass_score import paired_gain


def score(folder, dest):
    auth = sha(folder / "f42_joint_numeric_seal.json")
    receipt = validate(folder, auth)
    held = folder / "source/held.csv"
    original = json.loads((folder / "scores.json").read_text())
    if original["target_sha256"] != sha(held) or original["seal_sha256"] != auth:
        raise ValueError("The prospective scores and labels differ from their sources")
    rows = pd.read_csv(folder / "source/early.csv", dtype={"group": str}).merge(
        pd.read_csv(held), on="id", validate="one_to_one"
    )
    with np.load(folder / receipt["bank"]) as bank:
        if bank["ids"].tolist() != rows.id.tolist():
            raise ValueError("Original family order differs")
        names = bank["names"].tolist()
        forecasts = [bank["survival"]]
    original_count = len(names)
    for label, saved in (("2h", "fit"), ("1h", "fit_hourly")):
        with np.load(dest / saved / "forecasts.npz") as bank:
            if bank["ids"].tolist() != rows.id.tolist():
                raise ValueError("Clock-only family order differs")
            names.extend(label + "/" + name for name in bank["names"])
            forecasts.append(bank["survival"])
    survival = np.concatenate(forecasts)
    case_losses = np.column_stack(
        [losses(v, rows.wait.to_numpy(), rows.event.to_numpy()) for v in survival]
    )
    model = receipt["nominee"]
    panels = {}
    for site, site_rows in rows.groupby("site"):
        registered = original["sites"][site]["censored_log_6h"]
        dates = registered["dates"]
        errors = np.array(
            [case_losses[site_rows.index[site_rows.group == d]].mean(0) for d in dates]
        )
        known = np.array(
            [
                [registered["date_errors"][d][n] for n in names[:original_count]]
                for d in dates
            ]
        )
        np.testing.assert_allclose(
            errors[:, :original_count], known, rtol=0, atol=1e-12
        )
        fitted = {}
        for label in ("2h", "1h"):
            candidate = label + "/two_timing_classes_H1C1"
            index = names.index(candidate)
            compare = [model, model + "/ablation/independent", registered["best_rival"]]
            compare += [
                label + "/two_timing_classes_" + pair
                for pair in ("H0C0", "H0C1", "H1C0")
            ]
            comparison = {
                n: paired_gain(
                    errors[:, [index, names.index(n)]], 0, [candidate, n], 42
                )
                for n in compare
            }
            against_original = paired_gain(
                errors[:, [*range(original_count), index]],
                original_count,
                [*names[:original_count], candidate],
                42,
            )
            fitted[label] = {
                "all_42_prospective_methods": against_original,
                "named": comparison,
            }
        panels[site] = {
            "cases": len(site_rows),
            "dates": dates,
            "ranked": sorted(
                zip(names, errors.mean(0).tolist()), key=lambda pair: pair[1]
            ),
            "date_losses": {
                d: dict(zip(names, x.tolist())) for d, x in zip(dates, errors)
            },
            "comparisons": fitted,
        }
    out = {
        "scope": "Retrospective published-model reduction after F42 receiving results were known.",
        "original_seal_sha256": auth,
        "original_target_sha256": sha(held),
        "banks_sha256": {
            s: sha(dest / s / "forecasts.npz") for s in ("fit", "fit_hourly")
        },
        "original_nominee": model,
        "sites": panels,
    }
    (dest / "scores.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("dest", type=Path)
    run = score(**vars(cli.parse_args()))
    for site, panel in run["sites"].items():
        print(
            site,
            {
                label: row["all_42_prospective_methods"]["score"]
                for label, row in panel["comparisons"].items()
            },
        )
