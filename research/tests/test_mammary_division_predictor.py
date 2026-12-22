from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.mark.parametrize("use_local", [False, True])
def test_single_cell_probability_matches_the_scored_landmark(use_local):
    from lineage_clock import load
    from predict_mammary_division import forecast
    scored = load(ROOT / "results/sister_clock_clemson.json.gz")
    donors = load(ROOT / "results/sister_clock_donors.json.gz")
    i = next(i for i, r in enumerate(scored["rows"]) if r["sister_divided"] and r["mother_known"])
    row = scored["rows"][i]
    from math import log
    prediction = forecast(donors, row["age"], 20 + 12 * row["mother_lifetime_scaled"],
                          -6 * log(row["sister_recency"]), row["field"] if use_local else None)
    prefix = "local_" if use_local else "external_"
    primary = "empirical_age" if use_local else "age"
    assert prediction["primary_method"] == primary
    assert prediction["division_probability"] == pytest.approx(scored["predictions"][prefix+primary][i])
    for k, value in prediction["probabilities"].items():
        assert value == pytest.approx(scored["predictions"][prefix+k][i])


@pytest.mark.parametrize("args", [(8, None, None), (6, 0, None), (6, None, 8), (12, None, -1),
                                  (12, float("nan"), None)])
def test_inputs_must_be_observable(args):
    from predict_mammary_division import forecast
    with pytest.raises(ValueError):
        forecast({}, *args)


def test_clustered_scores_keep_paired_predictions_and_equal_field_weight():
    from rb_lineage_audit import compare
    rows = [{"id":"X/a/1","field":"X","split":False}]*4 + [{"id":"Y/b/1","field":"Y","split":True}]
    scores = compare(rows, [0]*5, [1]*5, bootstrap=True)
    assert scores["gain"] == 0
    assert scores["omit_one_field"] == {"X":1., "Y":-1.}
    assert scores["within_field_family_bootstrap_95"] == [0., 0.]


def test_reporter_mode_matches_the_frozen_cross_lab_scorer_and_uses_only_birth_and_measurement():
    import numpy as np
    from lineage_clock import load
    from predict_mammary_division import measured_forecast
    from rb_cdk2_cross_lab import interpolate
    fit=load(ROOT/"results/rb_cdk2_cross_lab_frozen.json.gz")
    pred=measured_forecast(fit,12.4,1.3)
    expected=interpolate(np.array([12.4]),np.array([1.3]),fit["coefficients"])
    assert pred["division_probability"]==pytest.approx(expected["age_interaction"][0])
    assert pred["probabilities"]["age"]==pytest.approx(expected["age"][0])
    for age,cdk2 in [(5.8,1.),(32,1.),(12,float("nan")),(12,-1.)]:
        with pytest.raises(ValueError):
            measured_forecast(fit,age,cdk2)


def test_history_forecast_returns_the_frozen_min_prediction_and_rejects_bad_windows():
    from daughter_reporter_history import probabilities
    from predict_mammary_division import history_forecast
    from lineage_clock import load
    fit=load(ROOT/"results/daughter_reporter_history_frozen.json.gz")["min"]
    row=dict(age=12.,hour=0,active=False,cdk2=1.4,prior_cdk2=.8)
    observed=history_forecast(fit,12.,1.4,.8)
    assert observed["division_probability"]==pytest.approx(probabilities([row],fit)["velocity"][0])
    for args in [(31.,1.4,1.1),(12,0,1.),(12,1.,float("nan"))]:
        with pytest.raises(ValueError):
            history_forecast(fit,*args)
