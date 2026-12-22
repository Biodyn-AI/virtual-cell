"""Verify matching ERK histories and score the optical endpoint follow-up."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_score import immutable
from repeat_erk_endpoint_history import NOMINEE
from repeat_erk_endpoint_public import TASKS
from repeat_erk_pulse_public import event_panels, save_bank
from repeat_erk_pulse_review import (
    acquisition_inference,
    comparison,
    coverage,
    nested_sensitivity,
    registered_names,
    validate_bank,
    verify_seal,
)
from repeat_erk_pulse_source import digest

PROJECT = {
    "anchor/endpoint",
    "anchor/response",
    *(
        f"{group}/{method}"
        for group in (
            "original",
            "augmented_direct",
            "personal_residual",
            "endpoint_residual",
        )
        for method in ("extra_trees", "boosted", "ensemble")
    ),
}


def check_same_inputs(left, right):
    with np.load(left) as previous, np.load(right) as current:
        for key in ("ids", "train_ids"):
            if not np.array_equal(previous[key], current[key]):
                raise ValueError(f"Different method context: {key}")


def uncertainty(dates):
    return acquisition_inference(dates, NOMINEE, family_alpha=0.05 / (46 * 47))


def historical_summary(rows, names, matrix, truth, parent):
    reports = {}
    for site, pos in rows.groupby("site").indices.items():
        valid = pos[np.isfinite(truth[pos])]
        q = rows.iloc[valid]
        ix = pd.MultiIndex.from_frame(q[["acquisition", "field", "minute"]])
        error = pd.DataFrame(
            np.abs(matrix[valid] - truth[valid, None]), columns=names, index=ix
        )
        dates = (
            error.groupby(level=[0, 1, 2])
            .mean()
            .groupby(level=[0, 1])
            .mean()
            .groupby(level=0)
            .mean()
        )
        previous = pd.DataFrame.from_dict(
            parent[site]["per_acquisition"], orient="index"
        ).add_prefix("parent/")
        if set(previous.index) != set(dates.index):
            raise ValueError("Historical acquisition rosters differ")
        panel = uncertainty(pd.concat([dates, previous.loc[dates.index]], axis=1))
        panel.update(issued=len(pos), measured=len(valid))
        reports[site] = panel
    return reports


def historical(parent, root):
    original = json.loads((parent / "development_last_event.json").read_text())[
        "panels"
    ]
    with np.load(root / "historical.npz") as bank:
        rows = pd.DataFrame(
            {k: bank[k] for k in ("site", "acquisition", "field", "minute")}
        )
        if set(bank["names"].tolist()) != PROJECT:
            raise ValueError("Historical predictor roster differs")
        reports = historical_summary(
            rows, bank["names"], bank["values"], bank["response"], original
        )
    for k, v in reports.items():
        if (v["issued"], v["measured"]) != (
            original[k]["issued"],
            original[k]["measured"],
        ):
            raise ValueError("Historical cell coverage differs")
    immutable(
        root / "historical_scores.json",
        {
            "historical_forecasts": digest(root / "historical.npz"),
            "parent_historical": digest(parent / "development_last_event.json"),
            "reports": reports,
        },
    )


def seal(parent, root):
    parent_stamp = verify_seal(parent)
    _, query = event_panels(parent)
    files = ["registered_plan.md", "repro/historical_design.md"]
    files.extend(
        str(p.relative_to(root)) for p in (root / "repro/issuing_code").glob("*.py")
    )
    names, values = validate_bank(parent / "primary_issued.npz", query.id, 94)
    all_forecasts = {"parent/" + n: values[:, j] for j, n in enumerate(names)}
    for stage, prefix in (("prospective", ""), ("matched_context", "matched4096/")):
        path = root / (stage + ".npz")
        names, values = validate_bank(path, query.id, PROJECT)
        with np.load(path) as stored:
            if not np.array_equal(
                stored["history_count"], query.history_count.to_numpy()
            ):
                raise ValueError("The forecast used different historical coverage")
        if stage == "matched_context":
            with (
                np.load(parent / "parts/primary/matched_context.npz") as old,
                np.load(path) as new,
            ):
                if not np.array_equal(
                    np.sort(old["train_ids"]), np.sort(new["train_ids"])
                ):
                    raise ValueError("Different limited fitting history")
        all_forecasts.update({prefix + n: values[:, j] for j, n in enumerate(names)})
        files.append(path.name)
    for task in TASKS:
        path = root / "parts" / (task + ".npz")
        names, values = validate_bank(path, query.id, registered_names(task))
        all_forecasts.update(
            {"augmented/" + task + "/" + n: values[:, j] for j, n in enumerate(names)}
        )
        files.append(str(path.relative_to(root)))
        if task != "boosted":
            origin = parent / "public_parts" / task
            new = root / "public_parts" / task
            expected = {p.relative_to(origin) for p in origin.glob("*/*.npz")}
            found = {p.relative_to(new) for p in new.glob("*/*.npz")}
            if not expected or expected != found:
                raise ValueError("A designated public context is missing")
            for part in sorted(expected):
                check_same_inputs(origin / part, new / part)
                files.append(str((new / part).relative_to(root)))
    save_bank(root / "joint_issued.npz", query.id, all_forecasts)
    files.append("joint_issued.npz")
    immutable(
        root / "joint_seal.json",
        {
            "parent_seal_sha256": parent_stamp,
            "methods": len(all_forecasts),
            "files": {f: digest(root / f) for f in sorted(files)},
        },
    )


def score(parent, root):
    stamp = verify_seal(parent)
    release = json.loads((root / "joint_seal.json").read_text())
    truth_receipt = json.loads((parent / "truth_receipt.json").read_text())
    if release["parent_seal_sha256"] != stamp or truth_receipt["joint_sha256"] != stamp:
        raise ValueError("Nonmatching physical release")
    for f, sha in release["files"].items():
        if digest(root / f) != sha:
            raise ValueError(f"Changed forecast or specification {f}")
    truth_file = parent / "primary_truth.csv"
    if truth_receipt["observed"]["primary"] != digest(truth_file):
        raise ValueError("Changed original held observations")
    truth = pd.read_csv(truth_file, float_precision="round_trip")
    _, q = event_panels(parent)
    if not np.array_equal(q.id, truth.id):
        raise ValueError("Different physical roster")
    names, bank = validate_bank(root / "joint_issued.npz", q.id, 168)
    future = truth.response.to_numpy()
    reports = {}
    for site, ix in q.groupby("site").indices.items():
        site_reports = {}
        for stratum, mask in (
            ("all", np.ones(len(ix), bool)),
            ("no_history", q.history_count.iloc[ix].to_numpy() == 0),
            ("one_previous", q.history_count.iloc[ix].to_numpy() == 1),
            ("two_or_more", q.history_count.iloc[ix].to_numpy() >= 2),
        ):
            issued = ix[mask]
            valid = issued[np.isfinite(future[issued])]
            if not len(valid):
                site_reports[stratum] = {"issued": len(issued), "measured": 0}
                continue
            idx = pd.MultiIndex.from_frame(
                q.iloc[valid][["acquisition", "field", "minute"]]
            )
            errors = pd.DataFrame(
                np.abs(bank[valid] - future[valid, None]), columns=names, index=idx
            )
            events = errors.groupby(level=[0, 1, 2]).mean()
            fields = events.groupby(level=[0, 1]).mean()
            dates = fields.groupby(level=0).mean()
            info = uncertainty(dates)
            info.update(
                issued=len(issued),
                measured=len(valid),
                field_coverage=coverage(q.iloc[issued], np.isfinite(future[issued])),
            )
            info["exact_nominee_aliases"] = [
                n
                for j, n in enumerate(names)
                if n != NOMINEE
                and np.array_equal(bank[issued, j], bank[issued, names.index(NOMINEE)])
            ]
            if stratum == "all":
                info["nested_95"] = nested_sensitivity(
                    events, NOMINEE, 4600 + (site == "Curie")
                )
                info["field_comparison"] = {
                    str(f): comparison(row, NOMINEE) for f, row in fields.iterrows()
                }
            site_reports[stratum] = info
        reports[site] = site_reports
    immutable(
        root / "scores.json",
        {"joint_sha256": digest(root / "joint_seal.json"), "reports": reports},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("historical", "seal", "score"))
    a = p.parse_args()
    {"historical": historical, "seal": seal, "score": score}[a.stage](a.parent, a.root)
