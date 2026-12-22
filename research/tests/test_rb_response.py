from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_activity_bypass_and_signal_floor_have_different_transfer_meanings():
    from rb_response_model import apparent_dose, signal_floor

    assert apparent_dose(0., .2) == 0.
    assert apparent_dose(.011, 0.) == pytest.approx(.011)
    # With 20% drug-independent reaction capacity the strongest effective
    # inhibition cannot exceed that from an ordinary 44 nM dose.
    assert apparent_dose(1e6, .2) == pytest.approx(.044, rel=1e-6)
    assert signal_floor(np.array([1., .4, 0.]), .1) == pytest.approx([1., .46, .1])


def test_withheld_molecular_dose_is_excluded_for_each_fold():
    from rb_response_model import splits
    dose=np.array([.01,.031623,.1,.31623,1.,3.1623,10.])
    for group in ("leave_one_dose","three_calibration_doses"):
        for train,held in splits(dose,group):
            assert len(set(train)&set(held))==0
            assert len(train)+len(held)==7
    assert list(splits(dose,"three_calibration_doses"))[0][0].tolist()==[0,3,6]


def test_substituting_vehicle_floor_preserves_latent_response_and_vehicle():
    from rb_response_score import transfer_floor

    assert transfer_floor(0., .1, .04) == pytest.approx(0.)
    old = np.log2(.1 + .9 * .2)
    assert 2**transfer_floor(old,.1,.04) == pytest.approx(.04+.96*.2)


def test_observation_weights_each_well_equally_even_at_unequal_cell_counts():
    from rb_response_score import fluorescence_summary

    wells = {"a":[1.,3.,5.],"b":[8.]*101}
    summary = fluorescence_summary(wells)
    assert summary["mean_well_median"] == 5.5
    assert summary["well_counts"] == {"a":3,"b":101}


def test_inference_reproduces_donor_freeze_and_rejects_extrapolation():
    from lineage_clock import load
    from rb_response_predict import estimate
    root = Path(__file__).resolve().parents[1]/"results"
    fit = load(root/"rb_response_frozen.json.gz")
    native = load(root/"rb_response_native.json.gz")
    for method in ("native_floor","hill_vehicle_floor","interpolation"):
        expected = fit["all_doses"]["forecasts"]["48"]["3.0"][method]
        assert estimate(fit,native,3,48,method,None,False) == pytest.approx(expected)
    with pytest.raises(ValueError):
        estimate(fit,native,11,48,"native_floor",None,False)
    with pytest.raises(ValueError):
        estimate(fit,native,3,48,"native_floor",None,True)


def test_recovery_fraction_retains_overshoot_and_generalizes_across_pulses():
    from rb_response_release import recover_by_analog
    # An analogue moves from 0.2 to 0.8, recovering three quarters of the deficit.
    assert recover_by_analog(.4,.2,.8) == pytest.approx(.85)
    assert recover_by_analog(.4,.2,1.2) == pytest.approx(1.15)
    with pytest.raises(ValueError):
        recover_by_analog(.4,1.,.8)


def test_clipped_histogram_interval_contains_all_unobserved_mass_placements():
    from rb_response_acute_score import median_bounds
    x=np.arange(.5,6.,1.)
    h=np.array([.1,3.,4.,2.2,.6,.4])
    bound=median_bounds(x,h,[1,2])
    for j in (1,2):
        full=h.copy()
        full[j]+=500
        median=x[np.flatnonzero(np.cumsum(full)>=np.sum(full)/2)[0]]
        assert bound["low"] <= median <= bound["high"]
    assert bound["low"] <= bound["visible"] <= bound["high"]


def test_acute_phase_gate_separates_the_physiological_reference_from_drug_sensitivity():
    from rb_response_predict import gated_acute

    assert gated_acute(-2., "S", .11, .5) == 0.
    assert gated_acute(-2., "G2", .11, .5) == 0.
    assert gated_acute(-2., "G1", .1, None) == -2.
    assert 2**gated_acute(-2., "G1", .1, .4) == pytest.approx(.4+.6*(.25-.1)/.9)
    with pytest.raises(ValueError):
        gated_acute(-2., "M", 0., None)
