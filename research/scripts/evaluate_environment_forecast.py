#!/usr/bin/env python3
"""Evaluate a registered data-only concentration forecast, preserving a target seal."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vhcell.forecast import (
    ELIGIBLE_CURVES, ELIGIBLE_REPLICATES, PLAN_SHA256, SOURCE_SHA256,
    TEST_TIMES, TRAIN_TIMES, DataQualityError, fit_forecasts,
    read_registered_table, score_forecasts,
)


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, record: dict) -> None:
    path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")


def run_evaluation(source: Path, output: Path, plan: Path) -> dict:
    """Seal training inputs and predictions before invoking target conversion.

    Each run has a new directory. Existing artifacts are never overwritten, and
    the registered source/plan must match before any numeric data are parsed.
    """
    if checksum(plan) != PLAN_SHA256:
        raise DataQualityError("Registration plan hash changed; this is not the registered evaluation.")
    rows = read_registered_table(source)
    predictions, training = fit_forecasts(rows)
    output.mkdir(parents=True, exist_ok=False)
    training_manifest = {
        "stage": "training_only_before_target_numeric_conversion",
        "source_sha256": SOURCE_SHA256, "registration_plan_sha256": PLAN_SHA256,
        "source_path": str(source.resolve()), "plan_path": str(plan.resolve()),
        "source": {
            "repository": "Radboud-YuLab/FluxProfilingREGP",
            "commit": "a5b70ce87e1ffa8b801e089dc2e76ef6f8dbd49e",
            "path": "data/MCF10A_metabolomics_data_raw.csv",
            "license": "GitHub CC0; byte-identical Figshare v1 distribution CC-BY-4.0; preserve attribution",
            "paper": "https://doi.org/10.1016/j.crmeth.2025.101275",
        },
        "train_times_h": list(TRAIN_TIMES), "test_times_h": list(TEST_TIMES),
        "curves": len(ELIGIBLE_CURVES), "analytes": len(ELIGIBLE_REPLICATES),
        "training_observations": training,
        "models": {"linear": "Per-curve OLS C=a+b*(time_h-26), trained only at22/24/26h",
                   "persistence": "Per-curve measured concentration at26h, unchanged at28/30h"},
        "scoring": {"primary": "Equal-analyte mean of within-analyte absolute errors in mM",
                    "rmse": "sqrt(equal-analyte mean of within-analyte mean squared errors)",
                    "selection": "All33 registered curves/all66 targets; no error-based exclusions"},
        "code_sha256": {"forecast.py": checksum(Path(__file__).resolve().parents[1] / "src/vhcell/forecast.py"),
                        "evaluate_environment_forecast.py": checksum(Path(__file__).resolve())},
        "python_version": platform.python_version(),
    }
    write_json(output / "training_manifest.json", training_manifest)
    columns = ["metabolite", "replicate", "timepoint", "linear_mM", "persistence_mM"]
    with (output / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(predictions)
    sealed = {
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "predictions_sealed_before_target_numeric_conversion",
        "source_sha256": SOURCE_SHA256, "registration_plan_sha256": PLAN_SHA256,
        "sealed_files_sha256": {name: checksum(output / name)
                                for name in ("training_manifest.json", "predictions.csv")},
    }
    write_json(output / "sealed_manifest.json", sealed)
    seal_sha256 = checksum(output / "sealed_manifest.json")
    # Verify the files again and score the serialized predictions, so the exact
    # artifact that was sealed is the one used for the held-out comparison.
    for name, digest in sealed["sealed_files_sha256"].items():
        if checksum(output / name) != digest:
            raise DataQualityError(f"Sealed artifact changed before scoring: {name}")
    with (output / "predictions.csv").open(newline="") as handle:
        sealed_predictions = [{"metabolite": row["metabolite"], "replicate": row["replicate"],
                               "timepoint": int(row["timepoint"]),
                               "linear_mM": float(row["linear_mM"]),
                               "persistence_mM": float(row["persistence_mM"])}
                              for row in csv.DictReader(handle)]
    # This is the first and only call that converts 28/30h outcome strings.
    scores = score_forecasts(rows, sealed_predictions)
    scored_rows = scores.pop("scored_rows")
    with (output / "scored_predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns + ["observed_mM"])
        writer.writeheader()
        writer.writerows(scored_rows)
    summary = {
        "schema_version": 1, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "completed": True, "stage": "retrospective_reported_subset_concentration_forecast",
        "source_sha256": SOURCE_SHA256, "registration_plan_sha256": PLAN_SHA256,
        "sealed_manifest_sha256": seal_sha256,
        "predictions_sealed_before_target_numeric_conversion": True,
        "training_observations": len(training), "test_observations": len(scored_rows),
        "curves": len(ELIGIBLE_CURVES), "analytes": len(ELIGIBLE_REPLICATES),
        "scores": scores,
        "result_files_sha256": {name: checksum(output / name) for name in ("scored_predictions.csv",)},
        "limitations": [
            "Reported subset may already reflect full-data processing/selection; no independent all-analyte claim.",
            "Replicate labels do not establish independent cultures; no held-out replicate claim.",
            "Concentration-only extrapolation; no cell counts, absolute fluxes, physical cell model or causal coupling.",
            "No prospective blindness or experimental mechanism validation is claimed.",
        ],
    }
    write_json(output / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/environment/data/MCF10A_metabolomics_data_raw.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=Path("docs/ENVIRONMENT_BENCHMARK_PLAN.md"))
    args = parser.parse_args()
    try:
        summary = run_evaluation(args.source, args.output, args.plan)
    except (DataQualityError, FileExistsError) as error:
        print(f"Evaluation failed without excluding observations: {error}", file=sys.stderr)
        return 1
    print(json.dumps({"output": str(args.output.resolve()), "completed": summary["completed"],
                      "scores": {name: {key: summary["scores"][name][key]
                                        for key in ("macro_mae_mM", "macro_rmse_mM", "negative_predictions")}
                                 for name in ("linear", "persistence")},
                      "skill_vs_persistence": summary["scores"]["skill_vs_persistence"],
                      "linear_improved_primary_mae": summary["scores"]["linear_improved_primary_mae"]}, indent=2))
    # A completed losing forecast is a valid benchmark result, not a software failure.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
