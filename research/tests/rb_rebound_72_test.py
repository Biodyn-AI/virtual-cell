"""Checks for the registered Harvard 72-hour pRB marker-fraction forecasts."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rb_rebound_72 import anchored_curves, forecast, mean_error


def test_second_day_only_and_matched_recovery():
    doses = np.array([.01, .1, 1., 10.])
    early = np.array([.79, .65, .34, .1])
    signals = {k: (early/.8, early/.8) for k in ("native_scale", "occupancy")}
    first = forecast(doses, early, .8, .8, signals, .25, 2)
    last = forecast(doses, early, .8, .8, signals, .25, 1)
    np.testing.assert_allclose(first["native_scale__half_twice"], .75*.8+.25*early)
    np.testing.assert_allclose(last["occupancy__g1_once"], .25*.8+.75*early)
    np.testing.assert_allclose(first["native_scale__half_once"], first["occupancy__half_once"])
    assert "observed__g1_twice" not in last


def test_anchor_information_is_limited_to_two_endpoints():
    doses = np.array([.01, .1, 1., 10.])
    reference = np.array([.8, .6, .25, .1])
    curves = anchored_curves(doses, reference, [.9, .3])
    np.testing.assert_allclose(curves["log_dose"], [.9, .7, .5, .3])
    np.testing.assert_allclose(curves["profile"][[0,-1]], [.9, .3])
    np.testing.assert_allclose(anchored_curves(doses, np.ones(4), [.9, .3])["profile"], curves["log_dose"])
    with pytest.raises(ValueError):
        anchored_curves(doses, reference, reference)
    assert mean_error([.3, .4], [.1, .8]) == pytest.approx(.3)


def test_pairwise_bounds_preserve_round_pairing():
    from rb_rebound_72_score import paired_gap
    rounds = {"1": {"native": .1, "occupancy": .12},
              "2": {"native": .3, "occupancy": .25}}
    answer = paired_gap(rounds, "native", "occupancy")
    assert answer["wins"] == 1
    assert (answer["min"], answer["max"]) == pytest.approx((-.02, .05))


def test_compound_rule_handles_flat_and_inverted_early_curves():
    from rb_rebound_72_compounds import calibrate
    doses = np.logspace(-2, 1, 4)
    flat = calibrate(doses, [.3]*4, [.8,.2], .75)
    np.testing.assert_allclose(flat["half_bounded_shape"], [.8,.6,.4,.2])
    curved = calibrate(doses, [.9, .1, 1., .3], [.2,.6], .75)
    assert np.all((curved["bounded_shape"] >= .2) & (curved["bounded_shape"] <= .6))
    np.testing.assert_allclose(curved["shift_in_log_dose"][[0,-1]], [.2,.6])


def test_predictor_rejects_invalid_assay_fractions():
    from rb_rebound_72_predict import interpolate
    with pytest.raises(ValueError, match="fraction"):
        interpolate([.01,.1,1.,10.], [.7,.6,.4,.2], [1.2,.5], .25)
    with pytest.raises(ValueError, match="dose"):
        interpolate([.01,.1,.1,10.], [.7,.6,.4,.2], [.9,.5], .25)


def test_gate_decomposition_assigns_cutoff_only_and_treated_only():
    from rb_rebound_72_threshold import decompose
    assert decompose(.2,.6,.2,.6) == pytest.approx({"change":.4,"cutoff":.4,"treated":0})
    assert decompose(.2,.2,.6,.6) == pytest.approx({"change":.4,"cutoff":0,"treated":.4})
    terms=decompose(.2,.4,.3,.8)
    assert terms["treated"] + terms["cutoff"] == pytest.approx(terms["change"])


def test_vehicle_cutoff_calibration_gives_each_well_equal_weight():
    from rb_rebound_72_vehicle import gated_rules
    wells = [np.array([1.,3.]),np.array([1.,1.,1.,1.])]
    pred = gated_rules(wells, 3., 2., .75)
    assert pred == pytest.approx({"vehicle":.75, "persistence":0., "new_cut":.25,
                                  "half_new_cut_vehicle":.5,"half_persistence_vehicle":.375})
