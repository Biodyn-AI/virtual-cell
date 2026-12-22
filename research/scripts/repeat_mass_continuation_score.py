"""Score all issued 12-hour detection probabilities by physical treatment and acquisition."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_mass_continuation_seal import digest, validate
from repeat_morphology_mass_score import paired_gain


def date_errors(frame, loss):
    p = pd.DataFrame(loss)
    p["date"] = frame.date.to_numpy()
    p["drug"] = frame.drug.to_numpy()
    p["well"] = frame.well.to_numpy()
    v = (
        p.groupby(["date", "drug", "well"], sort=True)
        .mean()
        .groupby(["date", "drug"])
        .mean()
        .groupby("date")
        .mean()
    )
    return list(v.index), v.to_numpy()


def review_panel(frame, labels, prob, names, choice, distinct):
    i = names.index(choice)
    out = {}
    v = prob
    for measure, loss in [
        ("Brier", (v - labels[:, None]) ** 2),
        (
            "log_loss",
            -labels[:, None] * np.log(np.clip(v, 1e-6, 1))
            - (1 - labels[:, None]) * np.log(np.clip(1 - v, 1e-6, 1)),
        ),
    ]:
        days, errors = date_errors(frame, loss)
        m = errors.mean(0)
        best = int(np.argmin(m))
        base = {
            "scored": len(frame),
            "dates": days,
            "ranking": sorted(dict(zip(names, m.tolist())).items(), key=lambda z: z[1]),
            "date_losses": {
                d: dict(zip(names, row.tolist())) for d, row in zip(days, errors)
            },
            "nominee_score": float(m[i]),
            "point_best": names[best],
        }
        if len(days) >= 2:
            base.update(paired_gain(errors, i, names, 44))
            kept = np.flatnonzero(distinct)
            sn = [names[k] for k in kept]
            base["strongest_distinct"] = paired_gain(
                errors[:, kept], sn.index(choice), sn, 44
            )
        out[measure] = base
    _, measured = date_errors(frame, labels[:, None])
    _, pr = date_errors(frame, v[:, [i]])
    out["actual_rate"] = float(measured.mean())
    out["nominee_mean_probability"] = float(pr.mean())
    out["events"] = int(labels.sum())
    out["issued"] = len(frame)
    boundaries = np.linspace(0, 1, 6)
    bins = np.minimum(np.searchsorted(boundaries[1:], v[:, i], side="right"), 4)
    curves = []
    for k in range(5):
        use = bins == k
        if use.any():
            _, a = date_errors(
                frame.iloc[np.flatnonzero(use)],
                np.column_stack([v[use, i], labels[use]]),
            )
            curves.append(
                {
                    "range": boundaries[k : k + 2].tolist(),
                    "cells": int(use.sum()),
                    "mean_predicted": float(a[:, 0].mean()),
                    "event_rate": float(a[:, 1].mean()),
                }
            )
    out["nominee_calibration"] = curves
    return out


def score(folder, auth):
    r = validate(folder, folder / "source_registration.json", auth)
    source = folder / "source"
    held = json.loads((source / "held_receipt.json").read_text())
    h = digest(source / "held.csv")
    if held["numeric_issue_sha256"] != auth or held["held.csv"]["sha256"] != h:
        raise ValueError("Unverified receiving labels")
    early = pd.read_csv(source / "early.csv")
    late = pd.read_csv(source / "held.csv")
    frame = early.merge(late, on="id", validate="one_to_one")
    nom = r["nominee"]
    with np.load(folder / r["forecasts"]) as z:
        names = z["names"].tolist()
        p = z["probs"].transpose(1, 0, 2)
        targets = z["targets"].tolist()
        if z["ids"].tolist() != frame.id.tolist():
            raise ValueError("Different receiving group order")
    panels = {}
    rates = {}
    c = names.index(nom)
    for site, ix in frame.groupby("site", sort=True).indices.items():
        block = frame.iloc[ix].reset_index(drop=True)
        v = p[ix]
        group = {}
        for k, t in enumerate(targets):
            labels = block[t].to_numpy(dtype=int)
            distinct = np.max(abs(p[:, :, k] - p[:, [c], k]), axis=0) >= 1e-12
            distinct[c] = True
            masks = {
                "all": np.ones(len(ix), bool),
                "field_imaged": block.field_imaged.to_numpy(dtype=bool),
            }
            for drug in sorted(block.drug.unique()):
                masks[drug] = block.drug.to_numpy() == drug
            for label, valid in masks.items():
                rows = np.flatnonzero(valid)
                if len(rows):
                    group[t + "/" + label] = review_panel(
                        block.iloc[rows],
                        labels[rows],
                        v[rows, :, k],
                        names,
                        nom,
                        distinct,
                    )
        a = block.original.to_numpy(bool)
        b = block.position.to_numpy(bool)
        same = block.same_detection.to_numpy()
        rates[site] = {
            "issued": len(block),
            "measured_original": int(a.sum()),
            "measured_position": int(b.sum()),
            "field_imaged": int(block.field_imaged.sum()),
            "after_field_end": int(block.after_field_end.sum()),
            "both_same": int((a & b & (same == 1)).sum()),
            "both_different": int((a & b & (same == 0)).sum()),
            "original_only": int((a & ~b).sum()),
            "position_only": int((~a & b).sum()),
            "neither": int((~a & ~b).sum()),
        }
        panels[site] = group
    out = {
        "family": 44,
        "seal_sha256": auth,
        "held_sha256": h,
        "nominee": nom,
        "coverage": rates,
        "panels": panels,
    }
    (folder / "scores.json").write_text(
        json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        {
            k: (v["original/all"]["Brier"]["rank"], v["original/all"]["Brier"]["gain"])
            for k, v in panels.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("auth")
    score(**vars(cli.parse_args()))
