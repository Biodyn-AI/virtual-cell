import numpy as np
import pytest

from scripts.repeat_rna_two_clock_transfer import clock_features, fit_exponent, forecast_panel, project


def clocks():
    return np.array([[[[80, 100], [80, 100]], [[40, 100], [40, 100]]],
                     [[[60, 100], [90, 100]], [[20, 100], [70, 100]]]])


def test_identical_rates_have_the_exact_exponential_limit():
    earlier = np.array([.8, .6])
    recent = np.array([.4, .3])
    np.testing.assert_allclose(project(recent, np.log(recent / earlier), 1), [.2, .15])
    np.testing.assert_array_equal(project(recent, np.log(recent / earlier), 0), recent)


def test_measurement_scatter_increases_rate_uncertainty():
    field = clock_features(clocks())
    assert field["log_ratio_variance"][1] > field["log_ratio_variance"][0]
    np.testing.assert_allclose(field["recent"], [80.5 / 201, 90.5 / 201])
    np.testing.assert_allclose(clock_features(clocks()[:, :, ::-1])["shrunk_log_ratio"],
                               field["shrunk_log_ratio"])


def test_known_exponent_and_equal_weight_per_source():
    row = {"recent": np.full(4, .6), "shrunk_log_ratio": np.full(4, np.log(.5))}
    truth = project(row["recent"], row["shrunk_log_ratio"], .5)
    assert fit_exponent([(row, truth)]) == .5
    wide = {k: np.tile(v, 21) for k,v in row.items()}
    assert fit_exponent([(wide, np.tile(truth, 21)), (row, truth)]) == .5


def test_extended_donor_grid_can_identify_a_rate_outside_the_original_limit():
    features = {"recent": np.array([.8, .6]), "shrunk_log_ratio": np.array([-.3, -.7])}
    truth = project(features["recent"], features["shrunk_log_ratio"], 2.5)
    assert fit_exponent([(features, truth)]) == 1.5
    assert fit_exponent([(features, truth)], max_exponent=5) == 2.5


def test_invalid_read_pairs_fail():
    invalid = clocks()
    invalid[1, 0, 0] = [101, 100]
    with pytest.raises(ValueError):
        clock_features(invalid)


def test_portable_panel_preserves_order_and_selects_the_frozen_chromosome_fold():
    counts = np.concatenate([clocks(), clocks()[:1]])
    counts[2, 1, 0] = [1, 2]
    ids, values = forecast_panel(np.array(["gB", "gA", "gC"]), np.array([3, 2, 1]),
                                 counts, {"0": 0., "1": 1.5})
    np.testing.assert_array_equal(ids, ["gB", "gA"])
    f = clock_features(counts[:2])
    np.testing.assert_allclose(values, project(f["recent"], f["shrunk_log_ratio"], np.array([1.5, 0.])))


def test_portable_panel_rejects_duplicate_genes():
    with pytest.raises(ValueError, match="unique"):
        forecast_panel(np.array(["g", "g"]), np.array([3, 3]), clocks(), {"0": 1., "1": 1.})


def test_optional_ridge_uses_original_units_time_and_the_query_chromosome():
    weights = {"recent": 0.25, "hours": -0.01}
    fit = {"0": {"weights": weights, "intercept": 0.1},
           "1": {"weights": weights, "intercept": -0.7}}
    args = (np.array(["odd", "even"]), np.array([1, 2]), clocks(), {"0": 1., "1": 1.})
    ids, base = forecast_panel(*args)
    corrected_ids, corrected = forecast_panel(*args, ridge=fit, hours=6)
    np.testing.assert_equal(ids, corrected_ids)
    expected = base + .25 * clock_features(clocks())["recent"] - .06 + [-.7, .1]
    np.testing.assert_allclose(corrected, np.clip(expected, 0, 1))
    with pytest.raises(ValueError, match="hours"):
        forecast_panel(*args, ridge=fit)
