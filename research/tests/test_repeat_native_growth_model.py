import numpy as np
from repeat_native_growth_model import fundamental, issue


def test_constant_fields_remain_constant_in_every_physical_rule_and_candidate():
    counts = np.tile(np.array([[30], [80], [170]], dtype=float), (1, 25))
    result, info = issue(counts, np.array(["a", "a", "b"]), np.array(["l", "l", "l"]))
    assert all(np.allclose(value, 0, atol=1e-10) for value in result.values())
    assert info["max_selection_hour"] == 24


def test_calibration_does_not_read_beyond_its_observed_prefix():
    counts = np.array([4 * np.exp(0.07 * np.arange(25)), 5 + 0.4 * np.arange(25)])
    changed = counts.copy()
    changed[:, 13:] = 99999
    a = fundamental(counts[:, :13], np.array(["a", "a"]), np.array(["l", "l"]), 12)
    b = fundamental(changed[:, :13], np.array(["a", "a"]), np.array(["l", "l"]), 12)
    assert a.keys() == b.keys()
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])


def test_exponential_and_linear_forecasts_recover_their_generating_traces():
    t = np.arange(25)
    raw = np.array([10 * np.exp(0.01 * t) - 1, 10 + t])
    y = fundamental(raw, np.array(["a", "a"]), np.array(["l", "l"]), 12)
    assert abs(y["empirical/recent_log"][0] - 12 * 0.01 / np.log(2)) < 1e-10
    assert abs(y["empirical/linear_count_12"][1] - np.log2(47 / 35)) < 1e-10
