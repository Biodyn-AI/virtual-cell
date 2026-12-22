"""Summarize every historical leave-whole-acquisition-group-out ERK forecast."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def summarize(group_errors, names, candidate):
    average = group_errors.mean(axis=0)
    others = np.arange(len(names)) != candidate
    best = average[others].min()
    strongest = [name for i, name in enumerate(names) if others[i] and np.isclose(average[i], best, atol=1e-12, rtol=0)]
    # Four acquisition groups allow all 4**4 ordered nonparametric group resamples.
    differences = []
    for selection in product(range(len(group_errors)), repeat=len(group_errors)):
        scores = group_errors[list(selection)].mean(axis=0)
        differences.append(scores[others].min() - scores[candidate])
    return {"method_mae": dict(zip(names, average.tolist(), strict=True)),
            "strongest": strongest, "gain": float(best-average[candidate]),
            "rank": 1+int(np.sum(average < average[candidate]-1e-12)),
            "group_paired_gain_95": np.quantile(differences, [.025,.975]).tolist(),
            "group_resamples": len(differences)}


def review(stage):
    name = "standardized/calibrated_field_adaptation"
    packet = stage / "historical_native.npz"
    predictions = stage / "clemson_calibrated_group.npz"
    issue = json.loads(predictions.with_suffix(".json").read_text())
    if digest(packet) != issue["packet_sha256"] or digest(predictions) != issue["sha256"] or issue["external"]:
        raise ValueError("Historical forecast provenance differs")
    with np.load(packet, allow_pickle=False) as history, np.load(predictions, allow_pickle=False) as bank:
        groups = history["groups"]
        if not np.array_equal(groups, bank["labels"]):
            raise ValueError("Historical groups differ from the prediction output")
        names = bank["names"].tolist()
        errors = np.abs(history["y"][:, None] - bank["values"])
        scales = history["x"][:, 4]
        if len(set(groups)) != 4 or len(names) != 39 or np.any(scales <= 0):
            raise ValueError("Historical group roster, scale or method roster differs")
        report = {"nominee": name, "evaluated_rows": len(errors), "held_groups": {}, "prediction_sha256": issue["sha256"]}
        for key, losses in (("native", errors), ("field_iqr", errors/scales[:, None])):
            by_group = []
            for group in sorted(set(groups)):
                rows = groups == group
                avg = losses[rows].mean(axis=0)
                by_group.append(avg)
                record = report["held_groups"].setdefault(group, {"cells": int(rows.sum())})
                record[key] = dict(zip(names, avg.tolist(), strict=True))
            report[key] = summarize(np.asarray(by_group), names, names.index(name))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    save_json(args.output, review(args.stage))
