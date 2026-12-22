import numpy as np
import pytest

from repeat_rna_kinetic_posterior import forecast_conversion


def test_fixed_half_life_halves_excess_conversion_every_two_hours():
    depth = np.array([[300., 200., 400.]])
    zero = np.zeros_like(depth)
    forecast = forecast_conversion(zero + 10, depth, zero, zero, [np.log(2) / 2],
                                   baseline=.04, strength=20, background=.001,
                                   depth_cap=200, log_rate_sd=0)
    np.testing.assert_allclose(forecast[:, 1] - .001, (forecast[:, 0] - .001) / 2)
    np.testing.assert_allclose(forecast[:, 2] - .001, (forecast[:, 0] - .001) / 4)


def test_lower_second_time_measurement_predicts_less_label_at_four_hours():
    depth = np.full((2, 3), 1000)
    initial = np.full((2, 3), 95)
    late = np.array([[17, 18, 19], [74, 75, 76]])
    kwargs = dict(baseline=.08, strength=20, background=.001, depth_cap=150, log_rate_sd=.8)
    forecast = forecast_conversion(initial, depth, late, depth, [.16, .16], **kwargs)
    assert 0 < forecast[0, 2] < forecast[1, 2] < 1
    reverse = forecast_conversion(initial[:, ::-1], depth, late[:, ::-1], depth, [.16, .16], **kwargs)
    np.testing.assert_allclose(forecast, reverse)


def test_assay_depth_limits_duplicate_information_from_one_culture():
    first = np.array([[2., 4., 7.]])
    depth = np.full_like(first, 200.)
    args = dict(baseline=.02, strength=5, background=.0005, depth_cap=100, log_rate_sd=.7)
    a = forecast_conversion(first, depth, first / 2, depth, [.2], **args)
    b = forecast_conversion(first * 15, depth * 15, first * 7.5, depth * 15, [.2], **args)
    np.testing.assert_allclose(a, b)


def test_rejects_impossible_counts():
    with pytest.raises(ValueError):
        forecast_conversion([[11]], [[10]], [[0]], [[0]], [.1], baseline=.02, strength=20,
                            background=.001, depth_cap=500, log_rate_sd=.7)


def test_missing_historical_measurements_leave_the_original_forecast_unchanged():
    from repeat_rna_kinetic_posterior import reference_rate_evidence

    events = np.array([[[5, 6], [0, 0], [0, 0]]])
    depth = np.array([[[90, 110], [0, 0], [0, 0]]])
    args = dict(baseline=.05, strength=10, background=.001, depth_cap=200, log_rate_sd=.8)
    evidence = reference_rate_evidence(events, depth, [.2], **args)
    np.testing.assert_allclose(evidence, 0, atol=1e-12)
    args2 = (events[:, 0], depth[:, 0], events[:, 1], depth[:, 1], [.2])
    np.testing.assert_allclose(forecast_conversion(*args2, **args),
                               forecast_conversion(*args2, **args, rate_log_evidence=evidence))


def test_reference_with_faster_washout_reduces_the_receiving_forecast():
    from repeat_rna_kinetic_posterior import reference_rate_evidence

    source = np.array([[[160], [60], [22]], [[160], [145], [130]]])
    depth = np.full_like(source, 2000)
    args = dict(baseline=.08, strength=10, background=.001, depth_cap=1000, log_rate_sd=.7)
    evidence = reference_rate_evidence(source, depth, [.2, .2], **args)
    zero = np.zeros((2, 1))
    pred = forecast_conversion(source[:, 0], depth[:, 0], zero, zero, [.2, .2], **args,
                               rate_log_evidence=evidence)
    assert pred[0, 2] < pred[1, 2] and np.allclose(evidence.max(axis=1), 0)
