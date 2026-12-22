"""Measure how much section-to-volume mismatch changes Seattle count accuracy."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_label_free_count_bank import BANKS
from repeat_label_free_count_issue import digest, protected_json, selected_rows
from repeat_label_free_count_release import approve_release
from repeat_label_free_count_review import combine
from repeat_label_free_count_score import evaluate


def section_rows(labels):
    full = np.asarray([r["whole_volume"] for r in labels])
    section = np.asarray([r["middle_section"] for r in labels])
    plus_one = np.asarray([r["adjacent_one"] for r in labels])
    plus_three = np.asarray([r["adjacent_three"] for r in labels])
    if not np.all(
        (0 <= section)
        & (section <= plus_one)
        & (plus_one <= plus_three)
        & (plus_three <= full)
    ):
        raise ValueError("The intersecting-object sets must be nested")
    return {
        "whole_volume": full,
        "middle_section": section,
        "three_sections": plus_one,
        "seven_sections": plus_three,
    }, {
        "all": np.ones(len(labels), dtype=bool),
        "all_objects_intersect": (full > 0) & (section == full),
        "some_outside_at_most_half": (section < full) & (section * 2 >= full),
        "more_than_half_outside": section * 2 < full,
        "empty_volume": full == 0,
    }


def review(stage):
    seal = approve_release(stage)
    root = stage / "axial_held"
    axial = json.loads((root / "summary.json").read_text())
    rows = [r for r in selected_rows(stage, "Seattle") if r["role"] == "held"]
    if axial["joint_release_sha256"] != seal or axial["fields"] != len(rows):
        raise ValueError("Incomplete source release")
    ids = [r["field"] for r in rows]
    groups = np.array([r["group"] for r in rows])
    physical = json.loads(
        (stage / "source_release/Seattle/physical_release.json").read_text()
    )
    labels = []
    for field in ids:
        source_path = stage / "source_release/Seattle" / (field + ".json")
        if digest(source_path) != physical["fields"][field]:
            raise ValueError("Changed original volume count")
        source = json.loads(source_path.read_text())
        obj = json.loads((root / (field + ".json")).read_text())
        if (
            obj["source_sha256"] != source["original"][field + ".ome.tif"]
            or obj["whole_volume"] != source["count"]
        ):
            raise ValueError(
                "Independent section and physical volume identities differ"
            )
        labels.append(obj)
    joint = json.loads((stage / "f47_joint_numeric_seal.json").read_text())
    files = {k: stage / "stages" / k / "Seattle/forecasts.npz" for k in BANKS}
    if any(str(p.relative_to(stage)) not in joint["files"] for p in files.values()):
        raise ValueError("Unsigned Seattle method field")
    names, values = combine(files, ids)
    targets, subsets = section_rows(labels)
    results = {}
    for group, mask in subsets.items():
        local = {
            "fields": int(mask.sum()),
            "dates": len(set(groups[mask])),
            "scores": {},
        }
        results[group] = local
        if not mask.any():
            continue
        endpoints = (
            targets
            if group == "all"
            else {k: targets[k] for k in ("middle_section", "whole_volume")}
        )
        for ep, target in endpoints.items():
            forecasts = {}
            for lane in ["native", "transfer"]:
                key = lane + ":" + joint["nominees"][lane]
                scores = evaluate(
                    names, values[:, mask], target[mask], groups[mask], key, draws=16384
                )
                forecasts[lane] = {
                    k: scores[k]
                    for k in [
                        "nominee",
                        "point_rank",
                        "point_margin",
                        "identical",
                        "best_competitor",
                        "draws",
                        "exact_ordered_draws",
                        "margin_distribution",
                    ]
                }
                if lane == "native":
                    forecasts["all_methods"] = scores["ranked"]
            local["scores"][ep] = forecasts
    protected_json(
        root / "unchanged_forecast_scores.json",
        {
            "scope": "Exploratory paired date bootstrap using unchanged full-volume forecasts. Subgroups defined by the original nuclear geometry.",
            "joint_seal": seal,
            "physical_axial_summary": digest(root / "summary.json"),
            "receiving_site": "Seattle",
            "results": results,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    review(p.parse_args().stage)
