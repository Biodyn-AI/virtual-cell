import numpy as np
import pytest

from repeat_rna_fraction_intervals import empirical_quantiles, fraction_scale


def test_effective_depth_approaches_the_counting_floor():
    p = np.full(3, .5)
    n = np.array([4., 100., 1e8])
    np.testing.assert_allclose(fraction_scale(p, n, "capped"), .5 * np.sqrt(1 / n + .01))
    np.testing.assert_allclose(fraction_scale(p, n, "counting"), .5 / np.sqrt(n))
    assert np.isfinite(fraction_scale([0., 1.], [0, 0], "capped")).all()


def test_historical_intervals_hold_the_median_and_recover_absolute_errors():
    center = np.full(5, .5)
    targets = np.array([.1, .3, .5, .7, .9])
    levels = np.array([.1, .25, .5, .75, .9])
    expected = .5 + np.sign(levels - .5) * np.quantile(abs(targets - center), abs(2 * levels - 1))
    actual = empirical_quantiles(center, targets, np.ones(5), [.5], [1.], levels)
    np.testing.assert_allclose(actual[0], expected)
    signed = empirical_quantiles(center, targets, np.ones(5), [.95], [1.], levels, signed=True)
    np.testing.assert_allclose(signed[0], np.clip(.95 + np.quantile(targets - center, levels), 0, 1))


def test_zero_scale_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        empirical_quantiles([.2], [.4], [0.], [.3], [1.], [.5])
