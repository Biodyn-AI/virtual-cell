import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_future_frames_and_monotone_intensity_mapping_leave_features_unchanged():
    from fucci_division_forecast import past_features
    r = np.random.default_rng(83)
    cycle = r.normal(size=(2, 220))
    first = past_features(cycle, 12)
    cycle[:, 145:] = 100.
    np.testing.assert_allclose(first, past_features(cycle, 12))
    np.testing.assert_allclose(first, past_features(np.exp(cycle), 12))


def test_last_observed_mitosis_is_excluded_from_risk_set():
    from fucci_division_forecast import at_risk
    assert not at_risk(8 * 12 + 1, 8)
    assert at_risk(8 * 12 + 2, 8)


def test_empirical_neighbor_summary_uses_horizon_and_median():
    from fucci_division_forecast import neighbor_predictions
    x = np.arange(90.)[:, None]
    times = np.arange(90.) / 3
    output = neighbor_predictions(x, x[[1, 86]], times, count=3)
    np.testing.assert_allclose(output, [[1/3, 1.], [86/3, 0.]])


def test_live_feature_input_accepts_a_measurement_ending_at_the_landmark():
    from fucci_division_forecast import live_features, past_features
    traces = np.random.default_rng(14).normal(size=(2, 97))
    for stored in (traces, traces[:, :, None]):
        np.testing.assert_equal(live_features(stored, 8), past_features(traces, 8))
