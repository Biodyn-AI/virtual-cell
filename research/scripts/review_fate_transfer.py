"""Recompute pooled CDK2 and population scores and check the public prediction API."""
import argparse
from pathlib import Path

import numpy as np

from fate_transfer_cdk2 import digest
from fate_transfer_predict import predict
from lineage_clock import load, save


def count_errors(predicted, truth):
    # Only endpoint digitization varies here. Keep the two reference controls
    # and each frozen forecast fixed; this range is not a sampling interval.
    guess, actual = np.asarray(predicted), np.asarray(truth)
    absolute = np.abs(np.log2(guess/actual))
    extremes = np.abs(np.log2(guess[:,None]/np.column_stack((actual-.02,actual+.02))))
    low = np.where(abs(guess-actual) <= .02, 0, extremes.min(1))
    return {"mae":float(absolute.mean()),"graphical_range":[float(low.mean()),float(extremes.max(1).mean())]}


def counts(rows, arrest_baseline=False):
    grouped = {}
    for arm_hour, row in rows.items():
        arm, hour = arm_hour.split("/")
        preds = dict(row["predicted"])
        if arrest_baseline:
            # A post hoc comparator given the published qualitative treatment
            # response. It holds deficient cells and extrapolates controls.
            preds["posthoc_arrest_or_continue"] = preds["persistence" if arm=="ZD" else "own_exponential"]
        for method, values in preds.items():
            group = grouped.setdefault(hour, {}).setdefault(method, {"guess":[],"truth":[],"arms":{}})
            group["guess"].extend(values)
            group["truth"].extend(row["observed"])
            group["arms"][arm] = {"predicted_mean":float(np.mean(values)),
                                  "observed_mean":float(np.mean(row["observed"])),
                                  **count_errors(values,row["observed"])}
    for methods in grouped.values():
        for record in methods.values():
            record.update(count_errors(record.pop("guess"),record.pop("truth")))
    return grouped


def review(folder):
    loaded = {}
    inputs = {}
    for name in ("prefix","clock","frozen","scores","count_scores","resupply_scores"):
        path = folder/f"fate_transfer_{name}.json.gz"
        loaded[name], inputs[name] = load(path), digest(path)
    groups = loaded["scores"]["outcomes"]
    reporter = {}
    for method in groups["MM/6"]["methods"]:
        by_group = [row["methods"][method] for row in groups.values()]
        reporter[method] = {metric:float(np.mean([row[metric] for row in by_group])) for metric in ("brier","auc")}
        reporter[method]["absolute_fraction_error"] = float(np.mean([
            abs(row["methods"][method]["predicted_low"] - row["low"]/row["measured"]) for row in groups.values()]))
    differences = []
    for arm, records in loaded["frozen"]["arms"].items():
        histories = np.array(loaded["prefix"][arm],dtype=float)
        laws = loaded["clock"]["laws"]
        for i, row in enumerate(records["rows"]):
            probs = predict(laws,arm,histories[row,-4:],[6,12])["probability_low"]
            for h, probability in zip((6,12),probs):
                differences.append(abs(probability-records["forecasts"][str(h)]["prefix_duration"][i]))
    if max(differences) > 1.e-12:
        raise ValueError("Public single-cell predictor disagrees with the frozen batch")
    return {"input_sha256":inputs, "reporter":reporter, "public_forecasts_checked":len(differences),
            "public_maximum_error":max(differences), "continuous":counts(loaded["count_scores"]["outcomes"],True),
            "resupplied":counts(loaded["resupply_scores"]["outcomes"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output,review(args.input_dir))
    print(digest(args.output))
