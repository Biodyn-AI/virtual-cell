"""Manufactured observer checks; no measured values or calibration defaults."""
import math

import pytest

from vhcell.reporter_observation import (
    OpticalCalibration, PhosphorylationCalibration, HillCalibration,
    optical_ratio, optical_fraction, phosphorylation_fraction,
    phosphorylation_signal, phosphorylation_pressure, empirical_response,
    empirical_ratio,
)


def optics(**changes):
    values=dict(long_zero=1.0,long_one=5.0,short_zero=4.0,short_one=1.0,
        provenance='manufactured two-state calibration')
    return OpticalCalibration(**(values|changes))


def hill(**changes):
    values=dict(half_ratio=4.0,exponent=1.2,free_magnesium_mM=0.7,
        ph_control='measured_correction',response_definition='manufactured response',
        provenance='manufactured calibration; not a biological constant')
    return HillCalibration(**(values|changes))


def test_optical_round_trip_endpoints_and_channel_gains():
    for calibration in (optics(),optics(long_zero=5.0,long_one=1.0),
            optics(long_zero=3.0,long_one=15.0)):
        for fraction in (0.0,0.01,0.2,0.5,0.9,1.0):
            ratio=optical_ratio(fraction,calibration)
            assert optical_fraction(ratio,calibration,
                observable='instantaneous_optical_ratio') == pytest.approx(fraction)
    # Folding a channel gain into both endpoint brightnesses is explicit.
    assert optical_ratio(0.2,optics(long_zero=3.0,long_one=15.0)) == pytest.approx(3*optical_ratio(0.2,optics()))


def test_singular_or_nonphysical_optical_calibrations_are_rejected():
    for changes in ({'long_zero':4.0,'long_one':1.0}, {'short_zero':0.0},
            {'short_one':-1.0},{'long_zero':-1.0},{'provenance':''}):
        with pytest.raises(ValueError): optics(**changes)


def test_binary64_collapsed_optical_endpoints_are_rejected():
    with pytest.raises(ValueError):
        optics(long_zero=1.4241628278061236,long_one=0.25970217042467025,
            short_zero=0.22961595716212646,short_one=0.041871449861532434)


def test_noise_outside_the_calibrated_interval_is_not_clipped():
    for value in (-0.01,1.01):
        with pytest.raises(ValueError): optical_ratio(value,optics())
    for ratio in (0.24,5.01):
        with pytest.raises(ValueError):
            optical_fraction(ratio,optics(),observable='instantaneous_optical_ratio')


@pytest.mark.parametrize('invalid',[True,False,math.nan,math.inf,-math.inf,'0.2'])
def test_nonfinite_boolean_and_text_inputs_are_rejected(invalid):
    with pytest.raises(ValueError): optical_ratio(invalid,optics())
    with pytest.raises(ValueError): optics(long_zero=invalid)
    with pytest.raises(ValueError): empirical_response(invalid,hill())


def test_phosphorylation_and_equilibrium_pressure_keep_distinct_meanings():
    calibration=PhosphorylationCalibration(0.1,0.6,'manufactured Phos-tag endpoints')
    signal=phosphorylation_signal(0.25,calibration)
    assert signal == pytest.approx(0.225)
    assert phosphorylation_fraction(signal,calibration,observable='calibrated_Ef_A') == pytest.approx(0.25)
    assert phosphorylation_pressure(signal,calibration,observable='calibrated_Ef_A',
        assumption='first_order_equilibrium') == pytest.approx(1/3)
    with pytest.raises(ValueError):
        phosphorylation_pressure(signal,calibration,observable='calibrated_Ef_A',assumption='dynamic_AMPK_activity')
    with pytest.raises(ValueError):
        phosphorylation_pressure(0.6,calibration,observable='calibrated_Ef_A',assumption='first_order_equilibrium')
    for endpoints in ((0.6,0.1),(-0.1,0.6),(0.1,1.1)):
        with pytest.raises(ValueError): PhosphorylationCalibration(*endpoints,'manufactured')


def test_empirical_hill_map_has_explicit_calibration_and_saturation():
    calibration=hill()
    assert empirical_response(calibration.half_ratio,calibration) == pytest.approx(0.5)
    for ratio in (0.0,0.01,0.5,4.0,100.0):
        response=empirical_response(ratio,calibration)
        assert empirical_ratio(response,calibration,
            observable='instantaneous_normalized_response') == pytest.approx(ratio)
    for changes in ({'half_ratio':0.0},{'exponent':-1.0},{'response_definition':''}):
        with pytest.raises(ValueError): hill(**changes)
    with pytest.raises(ValueError):
        empirical_ratio(1.0,calibration,observable='instantaneous_normalized_response')


def test_ph_and_magnesium_evidence_gate_physical_inverse_only():
    for calibration in (hill(ph_control='unknown'),hill(ph_control='conditional_assumption'),
            hill(free_magnesium_mM=None)):
        # A declared mathematical forward curve can be explored conditionally.
        assert empirical_response(4.0,calibration) == pytest.approx(0.5)
        with pytest.raises(ValueError):
            empirical_ratio(0.5,calibration,observable='instantaneous_normalized_response')
    assert empirical_ratio(0.5,hill(ph_control='verified_constant'),
        observable='instantaneous_normalized_response') == pytest.approx(4.0)


def test_positive_empirical_inverse_cannot_silently_underflow_to_zero():
    calibration=hill(half_ratio=1.0,exponent=0.001)
    with pytest.raises(ValueError,match='unrepresentable'):
        empirical_ratio(1e-300,calibration,observable='instantaneous_normalized_response')
    assert empirical_ratio(0.0,calibration,observable='instantaneous_normalized_response') == 0.0


def test_window_means_cannot_be_inverted_as_instantaneous_measurements():
    calibration=optics()
    mean_ratio=(optical_ratio(0.0,calibration)+optical_ratio(1.0,calibration))/2
    assert mean_ratio == pytest.approx(21/8)
    inverted=optical_fraction(mean_ratio,calibration,observable='instantaneous_optical_ratio')
    assert inverted == pytest.approx(4/5)
    assert inverted != pytest.approx((0.0+1.0)/2)
    with pytest.raises(ValueError): optical_fraction(mean_ratio,calibration,observable='WindowMean')
    with pytest.raises(ValueError): empirical_ratio(0.5,hill(),observable='WindowMean')
    with pytest.raises(ValueError):
        phosphorylation_fraction(0.2,PhosphorylationCalibration(0.1,0.6,'manufactured'),observable='WindowMean')
