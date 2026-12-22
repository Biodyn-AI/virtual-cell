import numpy as np
import pytest

from scripts.repeat_percentile_tabicl import regress, trees


def sample():
    rng = np.random.default_rng(77)
    x, y = rng.integers(0, 12, size=(2, 128, 6))
    y[:, 0] = 4
    y[:, 1] = np.repeat([3, 5], 64)
    query = rng.integers(0, 12, (39, 6))
    return x, y, query


def test_regression_uses_six_visible_and_reference_only_midpoints():
    x, y, query = sample()
    recorded = []
    def fake(a, b, q):
        np.testing.assert_array_equal(a, np.log1p(x.astype(float)))
        np.testing.assert_array_equal(q, np.log1p(query.astype(float)))
        recorded.append(b)
        return np.full(len(q), .4)
    output = regress(x, y, query, fake)
    assert len(recorded) == 5
    np.testing.assert_array_equal(recorded[0], np.repeat([.25, .75], 64))
    np.testing.assert_array_equal(output['tabicl_rank'][:, 0], .5)
    np.testing.assert_array_equal(output['tabicl_rank'][:, 1:], .4)
    np.testing.assert_allclose(output['tabicl_centered'], .5)


def test_centering_precedes_clipping_and_bad_panels_fail_closed():
    x, y, query = sample()
    pred = np.linspace(-.9, 1.7, len(query))
    forecast = lambda a, b, q: pred
    bank = regress(x, y, query, forecast)
    np.testing.assert_allclose(bank['tabicl_rank'][:, 3], pred.clip(0, 1))
    np.testing.assert_allclose(bank['tabicl_centered'][:, 3], (pred-pred.mean()+.5).clip(0, 1))
    for bad in (y[:-1], np.vstack([y, query]), y.astype(float)):
        with pytest.raises(ValueError):
            regress(x, bad, query, forecast)
    with pytest.raises(ValueError):
        regress(x, y, query, lambda a, b, q: pred*np.nan)


def test_tree_predictions_are_reproducible_and_equivariant_for_queries():
    x, y, q = sample()
    first, second = trees(x, y, q), trees(x, y, q[::-1])
    assert len(first) == len(second) == 4
    for name in first:
        assert first[name].shape == (39, 6)
        np.testing.assert_allclose(first[name], second[name][::-1], atol=1e-12)
        np.testing.assert_allclose(first[name][:, 0], .5)
