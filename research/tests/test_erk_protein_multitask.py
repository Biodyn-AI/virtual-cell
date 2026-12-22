"""Assay calibration, held-dose scoring and validation of the ERK reporter."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from erk_protein_multitask import dose_models, panel_scores, site_anchor


def test_donor_experiment_uses_only_four_minute_pair():
    assert site_anchor({"4/R1": 1, "4/R2": 3, "12/R2": 99}) == 2
    with pytest.raises(ValueError):
        site_anchor({"4/R1": 1})


def test_response_scales_bind_control_and_independent_anchor():
    raw = {"0": 1, "0.1": 1.05, "1": 1.5, "10": 2}
    models = dose_models(raw, 2)
    assert models["anchored_native"]["0"] == models["saturable"]["0"] == 0
    assert models["anchored_native"]["1"] == models["saturable"]["1"] == 2
    assert models["capped_ramp"]["10"] == 2
    assert models["anchored_native"]["10"] == pytest.approx(2.807354922057604)
    with pytest.raises(ValueError):
        dose_models({**raw, "1": 1}, 2)


def test_score_weights_sites_then_doses_then_replicates_and_excludes_anchor():
    records = {"A": {"0.1": [0, 2], "1": [10], "10": [3]},
               "B": {"0.1": [2]}}
    predictions = {g: {"flat": dict.fromkeys(doses, 0)} for g, doses in records.items()}
    assert panel_scores(records, predictions)["mean_MAE"]["flat"] == 2
    assert panel_scores(records, predictions)["by_site"]["A"]["flat"] == 2
    with pytest.raises(ValueError):
        panel_scores({"A": {"1": [2]}}, {"A": {"flat": {"1": 0}}})


def test_withdrawn_dose_channel_is_masked_before_attempting_arithmetic():
    from erk_protein_multitask import paired_dose_changes
    measurements = {"low1": 2.2, "ctrl1": 2., "anchor2": "removed", "ctrl2": 3.1, "missing": "NA"}
    pairs = {"0.1/R1": ("low1", "ctrl1"), "1/R2": ("anchor2", "ctrl2"), "3/R2": ("missing", "ctrl2")}
    contrasts = paired_dose_changes(measurements, pairs)
    assert set(contrasts) == {"0.1/R1", "3/R2"}
    assert contrasts["3/R2"] is None
    assert contrasts["0.1/R1"] == pytest.approx(.2)
