import numpy as np

from repeat_erk_poststim_calibrated import centered_features, fit_offset_and_persistence
from repeat_erk_poststim_harvard import physical_cells, linked_endpoint, clock_indices


def test_standardization_retains_stimulus_metadata_and_inverts_changes():
    x = np.arange(22, dtype=float).reshape(2, 11)
    scaled = centered_features(x)
    assert np.allclose(scaled[:, 3:5], [[0, 1], [0, 1]])
    assert np.array_equal(scaled[:, 5:], x[:, 5:])
    assert np.allclose(x[:, 3] + x[:, 4] * scaled[:, 0], x[:, 0])
    coef, offset = fit_offset_and_persistence(np.arange(5.), 2+np.arange(5.)/2, np.ones(5))
    assert np.allclose([coef, offset], [0.5, 2.], atol=1e-5)


def test_asof_collapse_and_unique_future_endpoint_are_physical():
    xy = np.array([[1, 2], [1, 2], [4, 5], [6, 6], [6, 6]])
    field, conflicts = physical_cells(xy, [1, 1, 0.5, 2, 3])
    assert conflicts == 1
    assert field[(1., 2.)] == (1., (0, 1))
    after, _ = physical_cells([[1, 4], [2, 4], [4, 7]], [1.5, 2, 3])
    assert linked_endpoint((0, 1), after)[1] == "branched"
    assert linked_endpoint((2,), after) == (3, "unique")
    assert linked_endpoint((4,), after)[1] == "unobserved"


def test_measured_clock_refuses_frame_beyond_deposited_tolerance():
    elapsed = np.arange(0., 240., 5.)
    assert clock_indices(elapsed, 21, [15, 30, 45, 90]) == [24, 27, 30, 39]
    import pytest
    with pytest.raises(ValueError, match="native"):
        clock_indices(np.array([0,5,50]), 0, [15])


def test_unavailable_clock_keeps_the_actual_native_measurements():
    import pytest
    from repeat_erk_poststim_harvard import UnavailableLandmark
    with pytest.raises(UnavailableLandmark) as caught:
        clock_indices(np.array([0., 5., 50.]), 0, [15])
    assert caught.value.indices == [1]
    assert caught.value.minutes == [5.]
