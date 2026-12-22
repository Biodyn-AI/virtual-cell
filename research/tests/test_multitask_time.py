import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from multitask_time_source import measurements, training_subset


def test_forecast_window_cannot_read_future_or_prebirth():
    signal = np.arange(100, dtype=float)
    observed = measurements(signal, 5)
    np.testing.assert_equal(observed, [8, 18, 28, 43, 58, 73])
    signal[31:] = 9999
    np.testing.assert_equal(measurements(signal, 5)[:3], observed[:3])
    assert np.isnan(measurements(signal[:45], 5)[3])
    signal[27:30] = np.nan
    assert np.isnan(measurements(signal, 5)[2])


def test_hash_cap_preserves_experiment_and_is_order_independent():
    ids = np.array(['b', 'a', 'd', 'c', 'e'])
    wells = np.array(['1', '1', '2', '2', '1'])
    values = np.ones((5, 6))
    values[-1, -1] = np.nan
    get = lambda indices: sorted(ids[indices][training_subset(ids[indices], wells[indices], values[indices], 1)])
    assert get(np.arange(5)) == get(np.arange(4, -1, -1))
    assert len(get(np.arange(5))) == 2
    assert 'e' not in get(np.arange(5))


def test_change_model_commutes_with_level_shift_and_reloads(tmp_path):
    from multitask_time_predict import apply_change, fit_change
    from vhcell.landmark_transfer import LandmarkTransfer

    rng = np.random.default_rng(42)
    pilots = rng.normal(size=(28, 3))
    outcomes = pilots[:, -1:] + np.broadcast_to(np.diff(pilots)[:, :1], (28, 3))
    groups = np.repeat(np.arange(4), 7)
    model = fit_change(pilots, outcomes, groups)
    model.save(tmp_path / 'clock.npz')
    loaded = LandmarkTransfer.load(tmp_path / 'clock.npz')
    expected = apply_change(model, pilots[:3])
    np.testing.assert_allclose(apply_change(loaded, pilots[:3] + 45), expected + 45)


def test_local_source_correction_is_invariant_to_assay_offset():
    from multitask_time_quiescence import corrected

    ref = np.array([[0.5, 1.0], [1.0, 0.5], [2.0, 1.0]])
    calibration = np.array([[0.6, np.nan], [1.1, 0.75], [2.2, 1.5]])
    query = np.array([[1.1, 0.6], [0.2, 1.2]])
    fixed = corrected(query, ref, calibration)
    np.testing.assert_allclose(fixed, query + [0.1, 0.375])
    np.testing.assert_allclose(corrected(query + 2, ref + 2, calibration + 3), fixed + 3)


def test_receiver_calibration_requires_paired_measurements_and_is_reusable():
    from multitask_time_predict import apply_calibration, calibration_offsets
    import pytest

    class Historical:
        def predict(self, x):
            return np.tile(x[:, :1] + 1, (1, 3))

    x = np.array([[0.1, 0.3, 0.4], [0.2, 0.2, 0.5], [0.25, 0.25, 0.45]])
    y = np.array([[0.45, 0.5, 0.75], [0.55, np.nan, 0.8], [0.50, 0.6, 0.8]])
    model = Historical()
    offsets = calibration_offsets(model, x, y)
    expected = 0.5 * (model.predict(x) + np.nanmedian(y - model.predict(x), axis=0)
                      + x[:, -1:] + np.nanmedian(y - x[:, -1:], axis=0))
    np.testing.assert_allclose(apply_calibration(model, x, offsets), expected)
    with pytest.raises(ValueError):
        calibration_offsets(model, x, y[:-1])
