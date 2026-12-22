"""Audit identical observed viability records and score the registered omission."""

import argparse
import json
from pathlib import Path

import numpy as np

from repeat_matrix_viability_repeat_score import verify_release
from repeat_matrix_viability_score import assess, collect


def group_records(source):
    seen = {}
    # Reverse both drug axes of the eight surrounding wells, six monotherapies and six doses.
    swap = [0, 3, 5, 1, 6, 2, 4, 7, 11, 12, 13, 8, 9, 10, 17, 18, 19, 14, 15, 16]
    ids, role, lines, pairs, inputs = (
        source[k] for k in ("ids", "anchor", "line", "pair", "x")
    )
    if inputs.shape != (len(ids), 20) or not np.isfinite(inputs).all():
        raise ValueError(
            "This quality-control cohort requires 20 finite observed inputs"
        )
    for row, name, anchor, line, pair in zip(inputs, ids, role, lines, pairs):
        key = min(tuple(row), tuple(row[swap]))
        seen.setdefault(key, []).append(
            dict(id=str(name), anchor=bool(anchor), line=str(line), pair=str(pair))
        )
    groups = [items for items in seen.values() if len(items) > 1]
    return {
        "all_registered": len(ids),
        "distinct_normalized_recorded_orientation_or_flip": len(seen),
        "groups": groups,
        "cross_role_groups": sum(len({r["anchor"] for r in g}) > 1 for g in groups),
    }


def roster(root):
    record = {}
    for site in ("Sanger", "Helsinki"):
        with np.load(root / f"{site}_inputs.npz") as source:
            record[site] = group_records(source)
    return record


def score(root, draws):
    verify_release(root)
    held = json.loads((root / "masked_physical_duplicates.json").read_text())
    if roster(root) != held:
        raise ValueError("Recorded input identity groups changed since registration")
    excluded = {
        row["id"]
        for group in held["Helsinki"]["groups"]
        for row in group
        if not row["anchor"]
    }
    ids, bank, _ = collect(root, "Helsinki")
    with np.load(root / "Helsinki_inputs.npz") as source:
        query = ~source["anchor"]
        if not np.array_equal(ids, source["ids"][query]):
            raise ValueError("Unexpected query order")
        meta = {k: source[k][query] for k in ("pair", "line", "plate", "experiment")}
    with np.load(root / "Helsinki_truth.npz") as measured:
        if not np.array_equal(ids, measured["ids"]):
            raise ValueError("Unexpected held response order")
        truth = measured["y"]
    keep = ~np.isin(ids, list(excluded)) & np.isfinite(truth)
    output = {
        "omitted_ids": sorted(excluded),
        "eligible_after_omission": int(keep.sum()),
    }
    for name, prefixes in (
        ("all_methods", ()),
        ("original_field", ("published_surface/", "published_rescue/")),
        ("expanded_field_before_rescue", ("published_rescue/",)),
        ("expanded_field_with_rescued_surfaces", ("published_surface/",)),
    ):
        models = {k: v for k, v in bank.items() if not k.startswith(prefixes)}
        complete = keep & np.isfinite(np.column_stack(list(models.values()))).all(1)
        output[name] = assess(
            {k: v[complete] for k, v in models.items()},
            truth[complete],
            {k: v[complete] for k, v in meta.items()},
            "Helsinki",
            draws,
        )
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=["roster", "score"])
    cli.add_argument("--draws", type=int, default=6000)
    args = cli.parse_args()
    if args.action == "roster":
        path = args.root / "masked_physical_duplicates.json"
        report = roster(args.root)
        if path.exists() and json.loads(path.read_text()) != report:
            raise ValueError("Refusing to replace a different blinded receipt")
    else:
        path = args.root / "duplicate_omission_scores.json"
        report = score(args.root, args.draws)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
