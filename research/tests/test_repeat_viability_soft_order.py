"""Synthetic tests of the common order correction and training-only selector."""
import numpy as np
import pytest
from scipy.optimize import minimize

from scripts import repeat_viability_soft_order as order


@pytest.mark.parametrize('reverse', (True, False))
def test_unique_order_solution(reverse):
    rng = np.random.default_rng(578)
    points = rng.uniform(-20, 140, (12, 9))
    anchors = points[:, [0, 2, 6, 8]]
    starts = points[:, [1, 3, 4, 5, 7]]
    for penalty, rho in ((.5, 1.), (200., .25), (2., 1600.)):
        z, norms = order.solve(starts, anchors, (penalty, rho), reverse=reverse)
        assert np.all(norms <= 1.e-7)
        for forecast, raw in zip(z, points, strict=True):
            def objective(v):
                grid = v.reshape(3, 3)
                weight = np.ones(9)
                weight[[0, 2, 6, 8]] = rho
                violation = sum(np.sum(np.maximum(np.diff(grid, axis=i) *
                                (-1. if reverse else 1.), 0.)**2) for i in [0, 1])
                return .5*(weight @ ((v-raw)**2)+penalty*violation)
            # Direct finite-difference minimization, independent of edge indexing.
            fit = minimize(objective, raw, method='BFGS')
            assert objective(forecast) <= fit.fun+1.e-7
            np.testing.assert_allclose(fit.x, forecast, atol=1.e-3, rtol=0.)
        swapped, _ = order.solve(starts[:, [1, 0, 2, 4, 3]], anchors[:, [0, 2, 1, 3]],
                                 (penalty, rho), reverse=reverse)
        np.testing.assert_allclose(z.reshape(-1, 3, 3), swapped.reshape(-1, 3, 3).transpose(0, 2, 1),
                                   atol=1.e-8, rtol=0.)


def test_no_violations_zero_and_bounds():
    z = np.array([[104., 103., 102., 90., 85., 60., 55., -1., -2.]])
    solution, norms = order.solve(z[:, [1, 3, 4, 5, 7]], z[:, [0, 2, 6, 8]], (10., 4.))
    np.testing.assert_array_equal(solution, z)
    assert np.all(norms == 0.)
    estimate = order.report(np.tile(z, (3, 1)), np.array([0., .5, 1.]))
    np.testing.assert_array_equal(estimate[:, 0], [100., 103., 103.])
    np.testing.assert_array_equal(estimate[:, -1], [0., 0., 0.])
    for values in ((1., 0.), (np.nan, 1.), (-1., 2.)):
        with pytest.raises(ValueError):
            order.solve(np.ones((1, 5)), np.zeros((1, 4)), values)


def test_anchor_endpoints_and_component_ablations():
    components = np.arange(4.)[:, None, None]*np.ones((4, 3, 5))
    h = np.array([0., .5, 1.])
    alternatives = order.starts(components, h)
    for key, expected in [('order', [.25, 1.25, 2.25]), ('average', [1.25]*3),
                          ('opposite', [2.25, 1.25, .25]), ('public', [0., 1., 2.]),
                          ('other', [1., 2., 3.])]:
        np.testing.assert_array_equal(alternatives[key][:, 0], expected)
    with pytest.raises(ValueError):
        order.starts(components, np.array([.2, 1., 1.]))


def test_independent_weights():
    losses = np.random.default_rng(578).uniform(3., 3.2, size=(5, 20))
    chosen = order.calibrate(losses, ['a', 'a', 'b', 'c', 'c'], np.array([0., 0., 0., 1., 1.]))
    targets = dict(shared=[1/8, 1/8, 1/4, 1/4, 1/4],
                   rows=[.2]*5, pairs=[1/6, 1/6, 1/3, 1/6, 1/6])
    for key, weights in targets.items():
        mass = np.exp((-np.array(weights)@losses)/.03)
        np.testing.assert_allclose(chosen[key], np.prod(order.GRID**(mass/mass.sum())[:, None], axis=0))
    with pytest.raises(ValueError):
        order.calibrate(losses, ['a']*5, np.zeros(5))
