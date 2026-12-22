"""Fixed temporal concentration forecasts; no cellular flux or growth inference.

The source is a previously reported subset. Numeric held-out targets are never
needed for fitting, eligibility, or choosing a model. The runner seals forecasts
before calling the separate scoring function.
"""

from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import io
import math
from pathlib import Path
from statistics import fmean, stdev


SOURCE_SHA256 = "561acdc3a591fe37a2e3a47ae8f391a58a4b92bafe8cb402a13f753b28d70864"
PLAN_SHA256 = "0a687e9b099209d89eb2b1a8518e1c4a239997fce52e876a43324edea3b7753a"
TRAIN_TIMES = (22, 24, 26)
TEST_TIMES = (28, 30)
ELIGIBLE_REPLICATES = {
    "Arg": ("2", "3"), "Asn": ("2", "3"), "Cys": ("2", "3"),
    "Glc": ("1", "2", "3"), "Gln": ("3",), "Glu": ("3",),
    "Gly": ("2", "3"), "Lac": ("1", "2", "3"), "Met": ("1", "2", "3"),
    "Phe": ("1",), "Pro": ("1", "2", "3"), "Ser": ("1", "2", "3"),
    "Thr": ("2", "3"), "Trp": ("3",), "Tyr": ("2", "3"), "Val": ("2", "3"),
}
ELIGIBLE_CURVES = tuple((metabolite, replicate)
                        for metabolite, replicates in ELIGIBLE_REPLICATES.items()
                        for replicate in replicates)
EXPECTED_KEYS = {(metabolite, replicate, str(time))
                 for metabolite, replicate in ELIGIBLE_CURVES
                 for time in TRAIN_TIMES + TEST_TIMES}


class DataQualityError(ValueError):
    """The registered dataset cannot be evaluated without changing eligibility."""


def validate_metadata(rows: list[dict]) -> dict[tuple[str, str, str], dict]:
    """Validate every declared key without converting any concentration value."""
    indexed = {}
    for row in rows:
        try:
            key = tuple(row[name] for name in ("metabolite", "replicate", "timepoint"))
        except KeyError as error:
            raise DataQualityError(f"Missing metadata column: {error}") from error
        if key not in EXPECTED_KEYS:
            raise DataQualityError(f"Unregistered curve/time key: {key}")
        if key in indexed:
            raise DataQualityError(f"Duplicate curve/time key: {key}")
        indexed[key] = row
    if set(indexed) != EXPECTED_KEYS:
        raise DataQualityError(f"Missing registered observations: {sorted(EXPECTED_KEYS - set(indexed))}")
    return indexed


def read_registered_table(source: Path) -> list[dict[str, str]]:
    """Verify immutable source bytes, then parse strings and metadata only."""
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != SOURCE_SHA256:
        raise DataQualityError("Source hash differs from the registered TableS1 file.")
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
    if reader.fieldnames != ["metabolite", "timepoint", "replicate", "mmol_gDW", "mmol_L"]:
        raise DataQualityError("The source schema differs from the registered columns.")
    rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise DataQualityError("Malformed CSV rows cannot be silently excluded.")
    validate_metadata(rows)
    return rows


def _finite_concentration(row: dict, stage: str) -> float:
    key = tuple(row[name] for name in ("metabolite", "replicate", "timepoint"))
    try:
        concentration = float(row["mmol_L"])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise DataQualityError(f"Invalid {stage} concentration at {key}") from error
    if not math.isfinite(concentration):
        raise DataQualityError(f"Nonfinite {stage} concentration at {key}")
    return concentration


def fit_forecasts(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Fit one OLS line per curve using only22/24/26h numeric observations.

    The second return value contains exactly the numeric training observations
    that must be sealed alongside predictions before targets are converted.
    """
    indexed = validate_metadata(rows)
    predictions = []
    training = []
    centered_times = [time - 26 for time in TRAIN_TIMES]
    mean_time = fmean(centered_times)
    denominator = math.fsum((time - mean_time) ** 2 for time in centered_times)
    for metabolite, replicate in ELIGIBLE_CURVES:
        concentrations = []
        for time in TRAIN_TIMES:
            concentration = _finite_concentration(indexed[metabolite, replicate, str(time)], "training")
            concentrations.append(concentration)
            training.append({"metabolite": metabolite, "replicate": replicate,
                             "timepoint": time, "concentration_mM": concentration})
        mean_concentration = fmean(concentrations)
        slope = math.fsum((time - mean_time) * (concentration - mean_concentration)
                          for time, concentration in zip(centered_times, concentrations)) / denominator
        intercept = mean_concentration - slope * mean_time
        for time in TEST_TIMES:
            forecast = intercept + slope * (time - 26)
            if not math.isfinite(forecast):
                raise DataQualityError(f"Nonfinite forecast for {(metabolite, replicate, time)}")
            predictions.append({"metabolite": metabolite, "replicate": replicate,
                                "timepoint": time, "linear_mM": forecast,
                                "persistence_mM": concentrations[-1]})
    return predictions, training


def _errors_summary(observations: list[dict], candidate: str) -> dict:
    errors = [row[candidate + "_mM"] - row["observed_mM"] for row in observations]
    mae = fmean(abs(error) for error in errors)
    mse = fmean(error * error for error in errors)
    if not math.isfinite(mae) or not math.isfinite(mse):
        raise DataQualityError("Scoring overflowed; no observations were excluded.")
    return {"observations": len(errors), "mae_mM": mae, "mse_mM2": mse,
            "rmse_mM": math.sqrt(mse),
            "negative_predictions": sum(row[candidate + "_mM"] < 0 for row in observations)}


def score_forecasts(rows: list[dict], predictions: list[dict]) -> dict:
    """Convert held-out targets only here; score all66 rows without exclusions."""
    indexed = validate_metadata(rows)
    expected_targets = {(metabolite, replicate, str(time))
                        for metabolite, replicate in ELIGIBLE_CURVES for time in TEST_TIMES}
    seen = set()
    scored = []
    for prediction in predictions:
        key = (prediction["metabolite"], prediction["replicate"], str(prediction["timepoint"]))
        if key not in expected_targets or key in seen:
            raise DataQualityError(f"Duplicate or unregistered prediction key: {key}")
        seen.add(key)
        if not all(math.isfinite(prediction[name]) for name in ("linear_mM", "persistence_mM")):
            raise DataQualityError(f"Nonfinite sealed prediction at {key}")
        scored.append({**prediction, "observed_mM": _finite_concentration(indexed[key], "target")})
    if seen != expected_targets:
        raise DataQualityError("The sealed predictions do not cover all66 test observations.")
    by_analyte, by_curve, by_time = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in scored:
        by_analyte[row["metabolite"]].append(row)
        by_curve[f"{row['metabolite']}:{row['replicate']}"].append(row)
        by_time[str(row["timepoint"])].append(row)
    scores = {"scored_rows": scored, "test_observations": len(scored),
              "negative_observations": sum(row["observed_mM"] < 0 for row in scored)}
    # Labels are not assumed to be independent cultures. This is descriptive
    # sample dispersion only, and cannot be estimated from a single label.
    scores["observed_replicate_dispersion"] = {}
    for name, group in by_analyte.items():
        scores["observed_replicate_dispersion"][name] = {}
        for time in TEST_TIMES:
            values = [row["observed_mM"] for row in group if row["timepoint"] == time]
            scores["observed_replicate_dispersion"][name][str(time)] = {
                "replicate_labels": len(values),
                "sample_sd_mM": stdev(values) if len(values) > 1 else None,
            }
    for candidate in ("linear", "persistence"):
        per_analyte = {name: _errors_summary(group, candidate) for name, group in by_analyte.items()}
        horizons = {}
        for time, group in by_time.items():
            analyte_metrics = [_errors_summary([row for row in group if row["metabolite"] == name], candidate)
                               for name in ELIGIBLE_REPLICATES]
            horizons[time] = {"observations": len(group),
                              "macro_mae_mM": fmean(item["mae_mM"] for item in analyte_metrics),
                              "macro_rmse_mM": math.sqrt(fmean(item["mse_mM2"] for item in analyte_metrics))}
        scores[candidate] = {
            "macro_mae_mM": fmean(item["mae_mM"] for item in per_analyte.values()),
            "macro_rmse_mM": math.sqrt(fmean(item["mse_mM2"] for item in per_analyte.values())),
            "negative_predictions": sum(row[candidate + "_mM"] < 0 for row in scored),
            "per_analyte": per_analyte, "per_horizon": horizons,
            "per_curve": {name: _errors_summary(group, candidate) for name, group in by_curve.items()},
        }
    reference = scores["persistence"]["macro_mae_mM"]
    scores["skill_vs_persistence"] = 1 - scores["linear"]["macro_mae_mM"] / reference if reference else None
    scores["linear_improved_primary_mae"] = scores["linear"]["macro_mae_mM"] < reference
    return scores
