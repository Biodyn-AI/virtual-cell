import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rb_late_state import distribution, cdf, mixture_fraction, mixed, quantiles, anchors


def test_distribution_weights_wells_equally_and_rejects_nonfinite_signal():
    reference = distribution([[0.] * 99, [1.]])
    assert cdf(reference, [.1])[0] == pytest.approx(.5)
    with pytest.raises(ValueError):
        distribution([[1., np.nan]])


def test_recovers_known_mixture_and_saturation_from_cdfs():
    lo = distribution([[-2.]])
    hi = distribution([[2.]])
    mix = mixed(lo, hi, .3)
    assert mixture_fraction(mix, lo, hi) == pytest.approx(.3)
    assert quantiles(mix, [.5, .9]) == pytest.approx([-2., 2.])
    assert anchors([1., .5, .2], .2) == pytest.approx([1., .375, 0.])


def test_ordinary_median_at_even_mass_and_no_zero_weight_tail():
    d = distribution([[0, 1, 4, 7]])
    assert quantiles(d, [.5])[0] == pytest.approx(2.5)
    assert quantiles(mixed(d, distribution([[1000.]]), 0.), [1.])[0] == 7.


def test_well_level_vehicle_median_returns_zero_for_different_acquisition_gains():
    from rb_late_state import reference_level, summarize
    wells = [np.array([0., 1., 2.]), np.array([4., 5., 6.])]
    assert summarize(wells, 2.5, reference_level(wells))["quantiles"][2] == pytest.approx(0.,abs=1e-12)


def test_local_slope_projection_uses_preceding_intervals_only(tmp_path, monkeypatch):
    import json
    import rb_late_state_dundee_score as d
    from rb_independent_division import digest
    table = tmp_path/"dundee-fraction-table.json"
    table.write_text(json.dumps({"hours":[0,16,24,32,48,72], "percent_pRB_negative":{
        "WT":[0,50,75,75,40,0], "p21KO":[0,50,50,50,50,50]}}))
    pdf=tmp_path/"crozier.pdf"
    pdf.write_bytes(b"test")
    monkeypatch.setattr(d,"TABLE_SHA",digest(table))
    monkeypatch.setattr(d,"PDF_SHA",digest(pdf))
    forecast=d.evaluate(tmp_path,{"predictions_fraction":{"zero":0}})["cases"]["WT"]["48"]
    assert forecast["observed"] == pytest.approx(.6)
    assert forecast["forecasts"]["last_two_slope_bounded"] == pytest.approx(.25)


def test_best_possible_mixture_identifies_unrepresented_intermediate_state():
    from rb_late_state_diagnose import minimax_weight
    low,high=distribution([[-2.,-1.]]),distribution([[1.,2.]])
    fit=minimax_weight(mixed(low,high,.37),low,high)
    assert fit["weight"] == pytest.approx(.37)
    assert fit["min_max_error_pp"] == pytest.approx(0)
    assert minimax_weight(distribution([[0.]]),low,high)["min_max_error_pp"] > 10


def test_public_predictor_averages_wells_and_rejects_invalid_dose():
    from rb_late_state_predict import predict
    refs={"vehicle":{"a":[1,2,4],"b":[2,4,8]}, "arrested":{"c":[1,1,1]}}
    assert predict(1.,refs,{}, {},"vehicle")["pRB_over_vehicle_median"][2] == pytest.approx(1.)
    with pytest.raises(ValueError):
        predict(0.,refs,{}, {},"vehicle")
