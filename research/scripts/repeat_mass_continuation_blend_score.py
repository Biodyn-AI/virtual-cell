"""Score the separate F50 issue against its controls and the entire signed F44 field."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_mass_continuation_blend_seal import validate as validate_new
from repeat_mass_continuation_score import review_panel
from repeat_mass_continuation_seal import digest, validate
from repeat_morphology_mass_score import paired_gain


def correct_family(panel, names, candidate, distinct):
    for metric in ("Brier", "log_loss"):
        row = panel[metric]
        if len(row["dates"]) < 2:
            continue
        errors = np.array(
            [[row["date_losses"][d][n] for n in names] for d in row["dates"]]
        )
        idx = names.index(candidate)
        row.update(paired_gain(errors, idx, names, 50))
        keep = np.flatnonzero(distinct)
        sub = [names[i] for i in keep]
        row["strongest_distinct"] = paired_gain(
            errors[:, keep], sub.index(candidate), sub, 50
        )


def score(original, folder):
    new_auth = digest(folder / "f50_joint_numeric_seal.json")
    old_auth = digest(original / "f44_joint_numeric_seal.json")
    new_receipt = validate_new(original, folder, new_auth)
    old_receipt = validate(original, original / "source_registration.json", old_auth)
    old_scores = json.loads((original / "scores.json").read_text())
    held = original / "source/held.csv"
    if (
        old_scores["held_sha256"] != digest(held)
        or old_scores["seal_sha256"] != old_auth
    ):
        raise ValueError("Held observations differ from the original release")
    early = pd.read_csv(original / "source/early.csv")
    frame = early.merge(pd.read_csv(held), on="id", validate="one_to_one")
    candidate = "F50/" + new_receipt["nominee"]
    with (
        np.load(original / old_receipt["forecasts"]) as old,
        np.load(folder / "forecasts.npz") as new,
    ):
        if (
            old["ids"].tolist() != frame.id.tolist()
            or new["ids"].tolist() != frame.id.tolist()
        ):
            raise ValueError("Cell identity mismatch")
        targets = old["targets"].tolist()
        names = old["names"].tolist() + ["F50/" + n for n in new["names"]]
        forecasts = np.concatenate([old["probs"], new["probs"]]).transpose(1, 0, 2)
    panels = {}
    for site, site_rows in frame.groupby("site"):
        reports = {}
        subset = {
            "all": site_rows,
            "field_imaged": site_rows[site_rows.field_imaged.astype(bool)],
        }
        subset.update(dict(tuple(site_rows.groupby("drug"))))
        for j, target in enumerate(targets):
            idx = names.index(candidate)
            distinct = (
                np.max(abs(forecasts[:, :, j] - forecasts[:, [idx], j]), axis=0)
                >= 1e-12
            )
            distinct[idx] = True
            for label, rows in subset.items():
                if rows.empty:
                    continue
                p = forecasts[rows.index, :, j]
                review = review_panel(
                    rows, rows[target].to_numpy(int), p, names, candidate, distinct
                )
                correct_family(review, names, candidate, distinct)
                reports[target + "/" + label] = review
        panels[site] = reports
    result = {
        "family": 50,
        "numeric_seal_sha256": new_auth,
        "original_seal_sha256": old_auth,
        "held_sha256": digest(held),
        "prospective_at_issue": new_receipt["prospective_at_issue"],
        "nominee": candidate,
        "coverage": old_scores["coverage"],
        "panels": panels,
    }
    (folder / "scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("folder", type=Path)
    result = score(**vars(cli.parse_args()))
    print({k: v["original/all"]["Brier"]["gain"] for k, v in result["panels"].items()})
