"""Audit the measured Vanderbilt 72h32m screen separately from the registered 72h target."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from repeat_dense_growth_pathways import blocked, complete_on_site, read
from repeat_dense_growth_repeat_reference import digest, growth
from repeat_dense_growth_source_audit import raw_observations

CLOCK = "72.533333333333303"


def delayed_records(late, original):
    rows = []
    remaining = set(original)
    for r in late:
        if r["source_clock72"] != "not_acquired":
            continue
        key = r["site"], r["plate"], r["well"], CLOCK
        if key not in remaining or r["count72"] or original[key] is None:
            raise ValueError(
                f"Unpaired delayed observation or present exact clock at {key}"
            )
        remaining.remove(key)
        rows.append(
            {
                **{
                    k: r[k]
                    for k in ("group_id", "site", "plate", "well", "role", "eligible")
                },
                "elapsed_hours": CLOCK,
                "count_delayed": original[key],
            }
        )
    if remaining:
        raise ValueError("Unrepresented original delayed well")
    return rows


def review(source, fit, output):
    receipt = json.loads((source / "f23_physical_release.json").read_text())
    seal_path = fit / "f23_joint_numeric_seal.json"
    future_path = source / "late_nuclear_counts.csv"
    if (
        digest(seal_path) != receipt["joint_forecast_sha256"]
        or digest(future_path) != receipt["late_physical_sha256"]
    ):
        raise ValueError("Unverified original release or forecast seal")
    seal = json.loads(seal_path.read_text())
    workbook = source / "audit_worksheets/Burnette.xlsx"
    future = read(future_path)
    delayed = delayed_records(future, raw_observations(workbook, {CLOCK}))
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=delayed[0])
        writer.writeheader()
        writer.writerows(delayed)

    points = {r["group_id"]: r for r in read(source / "target_groups.csv")}
    chemical = {r["group_id"]: r for r in read(source / "Burnette_pathway_roster.csv")}
    required = set(chemical)
    ordered = list(points)
    names = []
    matrices = []
    for field in ("forecast", "partial_forecast"):
        path = fit / seal[field]
        if digest(path) != seal["files"][seal[field]]:
            raise ValueError("Numeric forecast bank changed")
        with np.load(path) as bank:
            keep, values = complete_on_site(
                bank["group_id"].tolist(),
                bank["names"].tolist(),
                bank["values"],
                ordered,
                required,
            )
        if set(keep) & set(names):
            raise ValueError("Duplicated forecast method")
        names.extend(keep)
        matrices.append(values)
    matrix = np.vstack(matrices)
    indices = {k: i for i, k in enumerate(ordered)}
    groups = {}
    for rows, column, label in (
        (future, "count72", "exact"),
        (delayed, "count_delayed", "delayed"),
    ):
        for record in rows:
            gid = record["group_id"]
            if gid in required and record[column] != "":
                if gid in groups or points[gid]["physical_members"] != "1":
                    raise ValueError("Single original compound well required")
                compound = chemical[gid]
                change = growth(float(points[gid]["count48"]), float(record[column]))
                groups[gid] = (
                    compound["compound_id"],
                    compound["original_pathway"],
                    label,
                    change,
                )
    if set(groups) != required:
        raise ValueError(
            "The exact and delayed acquisitions do not cover the original treated field"
        )
    nominee = seal["nominee"]
    ix = names.index(nominee)
    paired = defaultdict(dict)
    for gid, (drug, _, label, change) in groups.items():
        if label in paired[drug]:
            raise ValueError("Duplicate treatment within a physical screen")
        paired[drug][label] = (gid, change)
    matched = {
        k for k, observed in paired.items() if set(observed) == {"exact", "delayed"}
    }
    panels = {}
    for key in ("delayed", "exact_matched", "all_combined"):
        errors = defaultdict(list)
        categories = {}
        for gid, (drug, pathway, label, y) in groups.items():
            if key == "delayed" and label != "delayed":
                continue
            if key == "exact_matched" and (label != "exact" or drug not in matched):
                continue
            pred = matrix[:, indices[gid]]
            errors[drug].append(abs(pred - y))
            categories[drug] = pathway
        drugs = sorted(errors)
        losses = np.stack([np.mean(errors[d], axis=0) for d in drugs])
        summary = blocked(
            losses, np.array([categories[d] for d in drugs]), names, nominee
        )
        average = losses.mean(0)
        summary.update(
            {
                "physical_groups": sum(map(len, errors.values())),
                "compounds": len(drugs),
                "nominee_rank": int(1 + (average < average[ix] - 1e-12).sum()),
                "best_native": min(
                    (
                        (n, float(z))
                        for n, z in zip(names, average, strict=True)
                        if "heno" in n.lower()
                    ),
                    key=lambda x: x[1],
                    default=None,
                ),
            }
        )
        panels[key] = summary
    peer = {}
    for label, other in (("exact", "delayed"), ("delayed", "exact")):
        errors = []
        for drug in sorted(matched):
            gid, y = paired[drug][label]
            reference = paired[drug][other][1]
            errors.append((abs(y - reference), abs(matrix[ix, indices[gid]] - y)))
        peer[label] = dict(
            zip(
                ("peer_mae", "nominee_mae"),
                map(float, np.mean(errors, axis=0)),
                strict=True,
            )
        )
    return {
        "status": "Post-release sensitivity using original measurements 32 minutes past the registered target in screen 3 and unchanged forecasts issued for hour 72.",
        "joint_sha256": receipt["joint_forecast_sha256"],
        "registered_late_sha256": receipt["late_physical_sha256"],
        "delayed_sha256": digest(output),
        "workbook_sha256": digest(workbook),
        "delayed_physical": len(delayed),
        "delayed_roles": dict(Counter(r["role"] for r in delayed)),
        "by_plate": dict(Counter(r["plate"] for r in delayed)),
        "methods": len(names),
        "nominee": nominee,
        "panels": panels,
        "matched_compounds": len(matched),
        "other_screen_as_peer": peer,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(review(args.source, args.fit, args.output), indent=2, sort_keys=True)
    )
