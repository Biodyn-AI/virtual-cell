"""Verify every Penn forecast before reconstructing the later fluorescence response."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_score import immutable
from repeat_erk_endpoint_history import NOMINEE
from repeat_erk_endpoint_public import TASKS as PUBLIC
from repeat_erk_endpoint_score import PROJECT, check_same_inputs
from repeat_erk_pulse_public import event_panels, save_bank
from repeat_erk_pulse_review import (
    PRIMARY,
    acquisition_inference,
    coverage,
    nested_sensitivity,
    registered_names,
    validate_bank,
)
from repeat_erk_pulse_source import digest, phase_minutes
from repeat_penn_erk_source import native_rows


def official_scope(query, lines):
    dates = query.groupby("acquisition").field.nunique()
    if (
        set(query.site) != {"Penn"}
        or len(dates) != 6
        or not dates.eq(2).all()
        or set(dates.index) != set(lines)
    ):
        raise ValueError("The registered six dates and twelve fields are required")
    counts = pd.Series(lines).value_counts()
    if counts.to_dict() != {"BEAS2B": 4, "STE1": 2}:
        raise ValueError("Changed receiving cell lines")
    return {
        "physical_sites": 1,
        "physical_dates": 6,
        "dates_per_line": counts.to_dict(),
        "technical_wells": int(dates.sum()),
    }


def field_references(observed):
    values = []
    for _, rows in observed.sort_values("track").groupby("minute"):
        if len(rows) > 1:
            y = rows.response.to_numpy()
            values.append(np.abs(y - np.roll(y, 1)).mean())
    return float(np.mean(values)) if values else None


def seal(root):
    _, q = event_panels(root)
    manifest = json.loads((root / "source_physical.json").read_text())
    lines = {r["date"]: r["cell_line"] for r in manifest["Penn"].values()}
    scope = official_scope(q, lines)
    files = [
        "registered_plan.md",
        "fields/early_registry.json",
        "events/registry.json",
        "source_physical.json",
        "repro/original_control_registry.json",
        "repro/curie_ode_response.csv",
        "repro/curie_published_ode/publisher_files.json",
    ]
    files.extend(
        str(p.relative_to(root))
        for folder in (
            root / "repro/issuing_code",
            root / "augmented/repro/issuing_code",
        )
        for p in folder.glob("*.py")
    )
    models = {}

    def add(path, names, prefix):
        labels, v = validate_bank(path, q.id, names)
        models.update({prefix + n: v[:, j] for j, n in enumerate(labels)})
        files.append(str(path.relative_to(root)))

    for task in PRIMARY:
        add(
            root / "parts/primary" / (task + ".npz"),
            registered_names(task),
            "parent/" + task + "/",
        )
    for stage, prefix in (("prospective", ""), ("matched_context", "matched4096/")):
        path = root / "augmented" / (stage + ".npz")
        add(path, PROJECT, prefix)
        with np.load(path) as bank:
            if not np.array_equal(bank["history_count"], q.history_count.to_numpy()):
                raise ValueError("Different historical feature coverage")
    with (
        np.load(root / "parts/primary/matched_context.npz") as a,
        np.load(root / "augmented/matched_context.npz") as b,
    ):
        if not np.array_equal(np.sort(a["train_ids"]), np.sort(b["train_ids"])):
            raise ValueError("Different matched fitting history")
    for task in PUBLIC:
        add(
            root / "augmented/parts" / (task + ".npz"),
            registered_names(task),
            "augmented/" + task + "/",
        )
        if task == "boosted":
            continue
        older = root / "public_parts" / task
        newer = root / "augmented/public_parts" / task
        previous = {p.relative_to(older) for p in older.glob("*/*.npz")}
        current = {p.relative_to(newer) for p in newer.glob("*/*.npz")}
        if not previous or previous != current:
            raise ValueError("Changed receiving public method contexts")
        for p in sorted(previous):
            check_same_inputs(older / p, newer / p)
            files.extend(
                [str((older / p).relative_to(root)), str((newer / p).relative_to(root))]
            )
    if len(models) != 168 or NOMINEE not in models:
        raise ValueError("Incomplete original competitor roster")
    save_bank(root / "joint_issued.npz", q.id, models)
    files.append("joint_issued.npz")
    immutable(
        root / "joint_seal.json",
        {
            "scope": scope,
            "methods": len(models),
            "rows": len(q),
            "files": {f: digest(root / f) for f in sorted(files)},
        },
    )


def verify(root):
    path = root / "joint_seal.json"
    release = json.loads(path.read_text())
    required = {
        "joint_issued.npz",
        "source_physical.json",
        "events/registry.json",
        "fields/early_registry.json",
        "registered_plan.md",
        "augmented/prospective.npz",
        "augmented/matched_context.npz",
        *("parts/primary/" + k + ".npz" for k in PRIMARY),
        *("augmented/parts/" + k + ".npz" for k in PUBLIC),
    }
    if release["methods"] != 168 or not required <= release["files"].keys():
        raise ValueError("Missing complete same-input forecast release")
    for f, sha in release["files"].items():
        if digest(root / f) != sha:
            raise ValueError("Different registered numerical or source file")
    return digest(path)


def observe(root):
    stamp = verify(root)
    reg = json.loads((root / "fields/early_registry.json").read_text())
    _, q = event_panels(root)
    truth = np.full(len(q), np.nan)
    physical = {}
    for field, positions in q.groupby("field").indices.items():
        path = root / "fields" / field / "source_registry.json"
        if digest(path) != reg[field]:
            raise ValueError("Different original early dataset")
        item = json.loads(path.read_text())
        src = root / "original" / (field + ".csv.gz")
        if digest(src) != item["original_sha256"]:
            raise ValueError("Different original field")
        held, first, audit = native_rows(
            src, phase_minutes(item["field"]["events"], "held")
        )
        if first != item["first"] or held.duplicated(["track", "minute"]).any():
            raise ValueError("Changed physical clocks")
        group = q.iloc[positions]
        key = pd.MultiIndex.from_arrays(
            [group.track, group.minute + 10], names=["track", "minute"]
        )
        y = held.set_index(["track", "minute"]).nucleus.reindex(key).to_numpy()
        valid = np.isfinite(y) & (y > 0)
        truth[positions[valid]] = np.log2(group.baseline.to_numpy()[valid] / y[valid])
        physical[field] = audit
    path = root / "held.csv"
    pd.DataFrame({"id": q.id, "response": truth}).to_csv(path, index=False)
    immutable(
        root / "truth_receipt.json",
        {"joint_sha256": stamp, "physical": physical, "response_sha256": digest(path)},
    )


def score(root):
    stamp = verify(root)
    receipt = json.loads((root / "truth_receipt.json").read_text())
    if receipt["joint_sha256"] != stamp or receipt["response_sha256"] != digest(
        root / "held.csv"
    ):
        raise ValueError("Unregistered observations")
    truth = pd.read_csv(root / "held.csv", float_precision="round_trip")
    _, q = event_panels(root)
    if not np.array_equal(q.id, truth.id):
        raise ValueError("State and forecast rosters differ")
    lines = {
        f: r["cell_line"]
        for f, r in json.loads((root / "source_physical.json").read_text())[
            "Penn"
        ].items()
    }
    q = q.assign(cell_line=q.field.map(lines), response=truth.response)
    names, values = validate_bank(root / "joint_issued.npz", q.id, 168)
    reports = {}
    for label, idx in {
        "all": np.arange(len(q)),
        **q.groupby("cell_line").indices,
    }.items():
        sel = idx[q.response.iloc[idx].notna().to_numpy()]
        if not len(sel):
            reports[label] = {"issued": len(idx), "measured": 0}
            continue
        measured = q.iloc[sel]
        ix = pd.MultiIndex.from_frame(measured[["acquisition", "field", "minute"]])
        error = pd.DataFrame(
            np.abs(values[sel] - measured.response.to_numpy()[:, None]),
            index=ix,
            columns=names,
        )
        events = error.groupby(level=[0, 1, 2]).mean()
        dates = events.groupby(level=[0, 1]).mean().groupby(level=0).mean()
        rep = acquisition_inference(dates, NOMINEE, family_alpha=0.05 / (49 * 50))
        rep["nested_95"] = nested_sensitivity(events, NOMINEE, 4900)
        rep["field_coverage"] = coverage(
            q.iloc[idx], q.response.iloc[idx].notna().to_numpy()
        )
        rep["alias"] = [
            m
            for j, m in enumerate(names)
            if m != NOMINEE
            and np.array_equal(values[idx, j], values[idx, names.index(NOMINEE)])
        ]
        refs = {field: field_references(g) for field, g in measured.groupby("field")}
        ref_frame = (
            measured[["field", "acquisition"]]
            .drop_duplicates()
            .assign(reference=lambda t, refs=refs: t.field.map(refs))
        )
        ref_mean = ref_frame.groupby("acquisition").reference.mean().mean()
        rep["different_cell_reference_mae"] = (
            float(ref_mean) if np.isfinite(ref_mean) else None
        )
        rep.update(issued=len(idx), measured=len(sel))
        reports[label] = rep
    immutable(root / "scores.json", {"joint_sha256": stamp, "reports": reports})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("seal", "held", "score"))
    a = p.parse_args()
    {"seal": seal, "held": observe, "score": score}[a.stage](a.root)
