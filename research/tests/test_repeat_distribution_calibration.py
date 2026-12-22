"""Direct integration and assignment for small probability forecasts."""
import itertools
import numpy as np
import pytest
from scripts import repeat_distribution_calibration as model
from scripts.repeat_surface_score import GRID, WIDTHS


def test_monotone_basis():
    p = np.linspace(0, 1, 21)[None, :]
    expanded = model.transforms(p)
    assert expanded.shape == (4, 21)
    assert (np.diff(expanded) >= 0).all()
    np.testing.assert_array_equal(expanded[:, [0, -1]], [[0, 1]] * 4)
    np.testing.assert_allclose(expanded[:, 5], [.0625, .4375, .15625, .34375])
    with pytest.raises(ValueError):
        model.transforms(np.array([[.4, .3]]))


def test_gram_and_uniform_permutation():
    probabilities = np.sort(np.random.default_rng(42).random((3, 4, len(WIDTHS))), axis=2)
    counts = np.asarray([0, 2, 14, 101])
    gram, gain = model.statistics(probabilities, counts)
    weights = np.array([.15, .55, .30])
    cdf = np.einsum('m,mct->ct', weights, probabilities)
    def score(order):
        return (((cdf[list(order)] - (counts[:, None] <= GRID[:-1])) ** 2) @ WIDTHS).mean()

    actual = score(range(4))
    np.testing.assert_allclose(weights @ gram @ weights, actual)
    np.testing.assert_allclose(weights @ gain, np.mean([score(order) for order in
                                                       itertools.permutations(range(4))]) - actual)


def test_quadratic_matches_enumeration():
    # The optimum lies on the face between columns 1 and 2, away from prior 0.
    x = np.array([[2., 2.], [1., 0.], [0., 1.]])
    weights, info = model.minimize_error(x @ x.T, 0, .1)
    np.testing.assert_allclose(weights, [0., .5, .5], atol=1e-10)
    assert info['stationarity'] < 1e-11
    # An unpenalized optimum can be nonunique.
    repeated = np.vstack([x, x[1]])
    weights, _ = model.minimize_error(repeated @ repeated.T, 0, 0)
    np.testing.assert_allclose(weights @ repeated, [.5, .5], atol=1e-10)
    for penalty in [0., 1e-4, .45, 50.]:
        weights, _ = model.minimize_error(x @ x.T, 0, penalty)
        a = np.arange(201) / 200
        grid = np.array([(i, j, 1-i-j) for i in a for j in a if i+j <= 1])
        def objective(w):
            return ((w @ x)**2).sum(-1) + penalty*((w-[1, 0, 0])**2).sum(-1)
        assert objective(weights) <= objective(grid).min() + 1e-10
        assert weights.min() >= 0 and abs(weights.sum() - 1) < 1e-12


def test_equal_labs_and_held_isolation():
    names = list(model.ANCHORS) + [k+':'+t for k in model.ANCHORS for t in model.TRANSFORMS]
    rng = np.random.default_rng(42)
    x = rng.normal(size=(4, 2, len(names), 55))
    panels = dict(zip('ABCD', x @ x.swapaxes(-2, -1) / 55))
    forecasts, checks = model.fit(panels, 'A', names)
    assert set(forecasts) == set(model.METHODS) and len(checks) == 12
    np.testing.assert_allclose(forecasts['calibrated'], (forecasts['common'] + forecasts['separate']) / 2)
    assert np.count_nonzero(forecasts['original'][:, len(model.ANCHORS):]) == 0
    assert np.count_nonzero(forecasts['population_only']) <= 10
    assert np.all(forecasts['common'][0] == forecasts['common'][1])
    panels['A'][:] = np.nan
    rerun, _ = model.fit(panels, 'A', names)
    for method, weights in forecasts.items():
        np.testing.assert_array_equal(weights, rerun[method])
        assert weights.min() >= 0
        np.testing.assert_allclose(weights.sum(1), 1)


def test_forecast_does_not_depend_on_extra_inputs_or_order():
    names = list(model.ANCHORS)
    x = np.sort(np.random.default_rng(815).random((len(names), 4, 2, 64)), axis=-1)
    weights = np.zeros((2, len(names)+32))
    weights[0, 0] = 1
    weights[1, -4] = 1
    output = model.predict(x, names, names, weights)
    np.testing.assert_allclose(output[:, 0], x[0, :, 0])
    np.testing.assert_allclose(output[:, 1], x[-1, :, 1]**2)
    extra = np.concatenate((x[::-1], x[:1]*np.nan))
    np.testing.assert_allclose(output, model.predict(extra, names[::-1]+['newer'], names, weights))
    with pytest.raises(ValueError):
        model.predict(x, names, names, weights*0.9)


def test_nearly_duplicate_forecasts_keep_small_gradient():
    # The affine minimum is far outside the simplex. A truncated least-squares
    # solve can drop the small singular direction and stall at an interior mix.
    x = np.array([[1., 0.], [1.-1.e-10, 4.e-8]])
    weights, info = model.minimize_error(x @ x.T, 0, 0.)
    assert info['stationarity'] < 1e-12
    np.testing.assert_array_equal(weights, [0., 1.])
