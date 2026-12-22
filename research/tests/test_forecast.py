"""Analytic and leakage checks for the registered concentration-only exercise."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import pytest

from vhcell.forecast import (
    ELIGIBLE_CURVES, SOURCE_SHA256, DataQualityError, fit_forecasts,
    read_registered_table, score_forecasts, validate_metadata,
)


def synthetic_rows():
    """All registered keys, with an exactly linear concentration of slope0.25."""
    return [
        {"metabolite": metabolite, "replicate": replicate, "timepoint": str(time),
         "mmol_L": str(2 + index + 0.25 * (time - 22)),
         "mmol_gDW": "must never be interpreted"}
        for index, (metabolite, replicate) in enumerate(ELIGIBLE_CURVES)
        for time in (22, 24, 26, 28, 30)
    ]


def test_all_registered_curves_have_exact_linear_forecasts():
    rows = synthetic_rows()
    predictions, training = fit_forecasts(rows)
    assert len(ELIGIBLE_CURVES) == 33
    assert len(predictions) == 66
    assert len(training) == 99
    scores = score_forecasts(rows, predictions)
    assert scores["linear"]["macro_mae_mM"] == pytest.approx(0, abs=1e-12)
    assert scores["persistence"]["macro_mae_mM"] == pytest.approx(0.75)
    assert scores["persistence"]["macro_rmse_mM"] == pytest.approx((0.625) ** 0.5)
    assert scores["skill_vs_persistence"] == pytest.approx(1)


def test_changing_or_poisoning_every_target_does_not_change_predictions():
    rows = synthetic_rows()
    predictions, training = fit_forecasts(rows)
    changed = deepcopy(rows)
    for row in changed:
        if row["timepoint"] in {"28", "30"}:
            row["mmol_L"] = "not a numeric target; forbidden during fitting"
    assert fit_forecasts(changed) == (predictions, training)
    with pytest.raises(DataQualityError, match="target"):
        score_forecasts(changed, predictions)


@pytest.mark.parametrize("change", ["missing", "duplicate", "unknown_curve", "unknown_time"])
def test_metadata_failures_are_not_silently_excluded(change):
    rows = synthetic_rows()
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows.append(dict(rows[0]))
    elif change == "unknown_curve":
        rows[0]["metabolite"] = "unregistered"
    else:
        rows[0]["timepoint"] = "32"
    with pytest.raises(DataQualityError):
        validate_metadata(rows)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "missing"])
def test_nonfinite_training_values_fail_before_forecasts(value):
    rows = synthetic_rows()
    rows[0]["mmol_L"] = value
    with pytest.raises(DataQualityError, match="training"):
        fit_forecasts(rows)


def test_macro_scores_weight_analytes_equally_despite_replicate_counts():
    rows = synthetic_rows()
    predictions, _ = fit_forecasts(rows)
    for prediction in predictions:
        if prediction["metabolite"] == "Glc":
            prediction["linear_mM"] += 1
    scores = score_forecasts(rows, predictions)
    assert scores["linear"]["macro_mae_mM"] == pytest.approx(1 / 16)
    assert scores["linear"]["macro_rmse_mM"] == pytest.approx(0.25)
    assert scores["linear"]["per_analyte"]["Glc"]["observations"] == 6


def test_negative_forecasts_are_counted_and_scored_without_clipping():
    rows = synthetic_rows()
    for row in rows:
        row["mmol_L"] = str(1 - 0.2 * (int(row["timepoint"]) - 22))
    predictions, _ = fit_forecasts(rows)
    scores = score_forecasts(rows, predictions)
    assert scores["linear"]["negative_predictions"] == 66
    assert scores["persistence"]["negative_predictions"] == 0
    assert scores["linear"]["macro_mae_mM"] == pytest.approx(0, abs=1e-12)


def test_zero_error_persistence_has_undefined_skill():
    rows = synthetic_rows()
    for row in rows:
        row["mmol_L"] = "2"
    predictions, _ = fit_forecasts(rows)
    assert score_forecasts(rows, predictions)["skill_vs_persistence"] is None


def test_replicate_dispersion_is_descriptive_and_missing_for_single_labels():
    rows = synthetic_rows()
    predictions, _ = fit_forecasts(rows)
    dispersion = score_forecasts(rows, predictions)["observed_replicate_dispersion"]
    assert dispersion["Gln"]["28"]["replicate_labels"] == 1
    assert dispersion["Gln"]["28"]["sample_sd_mM"] is None
    assert dispersion["Glc"]["28"]["sample_sd_mM"] == pytest.approx(1)


def test_source_hash_mismatch_is_rejected_before_parsing(tmp_path):
    source = tmp_path / "not_the_registered_source.csv"
    source.write_text("arbitrary content")
    assert hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256
    with pytest.raises(DataQualityError, match="hash"):
        read_registered_table(source)


def test_runner_seals_training_and_predictions_before_target_conversion(tmp_path):
    root = Path(__file__).resolve().parents[1]
    runner = runpy.run_path(str(root / "scripts/evaluate_environment_forecast.py"))
    run_evaluation = runner["run_evaluation"]
    rows = synthetic_rows()
    # These invalid targets must only be detected after a valid prediction seal.
    for row in rows:
        if row["timepoint"] in {"28", "30"}:
            row["mmol_L"] = "invalid held-out value"
    output = tmp_path / "sealed_run"
    real_score = score_forecasts
    called = []

    def check_seal_then_score(target_rows, predictions):
        seal = json.loads((output / "sealed_manifest.json").read_text())
        for relative, digest in seal["sealed_files_sha256"].items():
            assert hashlib.sha256((output / relative).read_bytes()).hexdigest() == digest
        training = json.loads((output / "training_manifest.json").read_text())
        assert len(training["training_observations"]) == 99
        called.append("sealed_before_score")
        return real_score(target_rows, predictions)

    with patch.dict(run_evaluation.__globals__, {
        "read_registered_table": lambda path: rows,
        "score_forecasts": check_seal_then_score,
    }):
        with pytest.raises(DataQualityError, match="target"):
            run_evaluation(tmp_path / "fixture.csv", output,
                           root / "docs/ENVIRONMENT_BENCHMARK_PLAN.md")
    assert called == ["sealed_before_score"]
    assert (output / "sealed_manifest.json").is_file()
    assert not (output / "summary.json").exists()
