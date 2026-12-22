import numpy as np
import pytest
from repeat_dry_mass_observability import predict, scored


def test_forecast_does_not_depend_on_which_held_ids_have_later_measurements():
    x = np.arange(60, dtype=float).reshape(10, 6)
    train = np.array([True] * 6 + [False] * 4)
    present = np.array([1, 0, 0, 1, 0, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(
        predict(x, train, present), predict(x, train, np.r_[present[:6], np.ones(4)])
    )
    output = predict(x, train, present)
    assert output.shape == (4, 6)
    assert np.all((output > 0) & (output < 1))


def test_observability_scores_all_issued_tracks_including_missing_ones():
    metrics = scored([0, 1, 1, 0], np.array([0.1, 0.8, 0.7, 0.2]))
    assert metrics["brier"] == pytest.approx((0.01 + 0.04 + 0.09 + 0.04) / 4)
    assert metrics["observed"] == 2 and metrics["issued"] == 4
