"""Small surface solves, conservation and order checks without laboratory data."""
import numpy as np
import pytest
from scipy.optimize import minimize

from scripts import repeat_viability_surface as surface


def sample():
    x = np.array([[[100., 90., 70.], [95., 85., 55.]],
                  [[110., 110., 110.], [70., 80., 90.]]])
    corners = np.array([[100., 77., 50., 42.], [90., 112., 70., 86.]])
    return x, corners, np.array([0., 1.])


def direct(z, x, c, bounded, penalties):
    """Literal objective evaluated by a separate finite difference optimizer."""
    a, b = z[:3], z[3:6]
    v = z[6:].reshape(3, 3)
    p = np.outer(*x)/100.
    g = v+p-(np.outer(a, x[1])+np.outer(x[0], b))/100.
    delta = z-np.r_[x.ravel(), p.ravel()]
    loss = .02*delta@delta
    measured = np.r_[x.ravel(), c]
    residual = np.r_[a, b, v[::2, ::2].ravel()]-measured
    if bounded:
        residual[measured == 100.] = np.minimum(residual[measured == 100.], 0.)
    loss += np.where(abs(residual) < 8., .5*residual**2, 8.*abs(residual)-32.).sum()
    for single, fitted, combined, gap in ((x[0], a, v.T, g.T), (x[1], b, v, g)):
        d = np.diff(single)
        loss += .5*penalties[0]*(np.diff(gap, axis=1)**2/(1.+(d/25.)**2)).sum()
        loss += .5*penalties[1]*(np.diff(gap, 2, axis=1)**2).sum()
        for row in [fitted, *combined]:
            loss += .5*penalties[2]*(np.maximum(0., np.diff(row))**2).sum()
    return loss


def test_finite_difference_minimum():
    x, c, flag = sample()
    p = np.array([[.25, .30, .1], [.8, .2, .5]])
    z, norms = surface.solve(x, c, flag, p)
    assert np.max(norms) < 1.e-7
    for i, estimate in enumerate(z):
        args = x[i], c[i], flag[i] == 0., p[i]
        alt = minimize(direct, np.full(15, 75.), args=args, method='BFGS',
                       jac='3-point', options={'gtol': 1.e-7, 'maxiter': 120})
        assert direct(estimate, *args) <= alt.fun + 1.e-8
        np.testing.assert_allclose(alt.x, estimate, atol=1.e-4)


def test_axis_order_symmetry_and_nonmonotone_singles():
    x, c, flag = sample()
    for mode in surface.VARIANTS:
        z, grad = surface.solve(x, c, flag, surface.FIXED, mode)
        alt, _ = surface.solve(x[::-1, ::-1], c[::-1, [0, 2, 1, 3]], flag[::-1],
                               surface.FIXED, mode)
        assert np.isfinite(z).all() and grad.max() <= 1.e-7
        np.testing.assert_allclose(z, surface.transpose(alt[::-1]), atol=1.e-8)


def test_zero_penalty_does_not_transfer_corners():
    x, c, flag = sample()
    z, norms = surface.solve(x, c, flag, np.zeros(3))
    expected = (x[:, 0, :, None]*x[:, 1, None, :]/100.).reshape(2, 9)
    np.testing.assert_allclose(z[:, [7, 9, 10, 11, 13]], expected[:, [1, 3, 4, 5, 7]])
    assert norms.max() < 1.e-7


def test_shapes_and_hidden_columns():
    x, c, flag = sample()
    z, _ = surface.solve(x, c, flag, surface.FIXED)
    for enriched, n in [(False, 11), (True, 35)]:
        rep = surface.design(x, c, flag, z if enriched else None)
        assert rep.shape == (4, n)
        np.testing.assert_allclose(rep[:2, :6]*50+75, x.reshape(2, 6))
        np.testing.assert_allclose(rep[2:, 6:10]*50+75, c[:, [0, 2, 1, 3]])
        if enriched:
            np.testing.assert_allclose(rep[:2, 11:26]*50+75, z)
    with pytest.raises(ValueError):
        surface.solve(x, np.ones((2, 9)), flag, surface.FIXED)
    for bad in [np.ones(2), [-1., 1., 1.], [1., np.nan, 1.]]:
        with pytest.raises(ValueError):
            surface.solve(x, c, flag, bad)


def test_penalty_weights_and_identical_losses():
    scope = np.array([0., 0., 0., 1.])
    loss = np.ones((4, 2))
    candidates = np.array([[.1, 0., 1.], [.4, 0., 4.]])
    keys = ['a', 'a', 'b', 'c']
    fit = surface.calibrate(loss, candidates, keys, scope)
    for pair in fit.values():
        np.testing.assert_allclose(pair, np.array([[.2, 0., 2.]]*2))
    loss[:, 1] = [1.2, 1.2, 1., .8]
    fit = surface.calibrate(loss, candidates, keys, scope)
    assert fit['split'][0, 0] < fit['joint'][0, 0] < fit['shared'][0, 0]
    assert fit['split'][1, 0] > fit['joint'][1, 0] > fit['shared'][1, 0]
    assert fit['rows'][0, 0] < fit['pairs'][0, 0] < fit['shared'][0, 0]
    np.testing.assert_allclose(fit['joint']**2, fit['split']*fit['shared'])


def test_variants_keep_strict_anchor_and_center():
    assert len(surface.grid('joint')) == 27
    assert len(surface.grid('no_slope')) == 9
    assert np.all(surface.grid('no_curve')[:, 1] == 0.)
    assert np.all(surface.grid('no_order')[:, 2] == 0.)
    x, c, flag = sample()
    z, _ = surface.solve(x, c, flag, surface.FIXED)
    assert surface.report(z, flag).shape == (2, 5)
    assert surface.report(np.full_like(z, 115.), flag)[0, 0] == 100.
    assert surface.report(np.full_like(z, 115.), flag)[1, 0] == 115.
