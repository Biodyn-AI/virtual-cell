"""Small analytic checks independent of the historical viability panels."""
import numpy as np
import pytest
import torch

from scripts import repeat_viability_slopes as slopes


def sample():
    x = np.array([[[100., 90., 70.], [95., 85., 55.]],
                  [[110., 110., 110.], [70., 80., 90.]]])
    corners = np.array([[81., 77., 50., 42.], [90., 112., 70., 86.]])
    return x, corners, np.array([0., 1.])


def test_packing_order_and_reconstruction():
    x, corners, scope = sample()
    f = slopes.design(x, corners, scope)
    assert f.shape == (4, 36)
    np.testing.assert_allclose(f[:2, :6]*50+75, x.reshape(2, 6))
    np.testing.assert_allclose(f[2:, 6:10]*50+75, corners[:, [0, 2, 1, 3]])
    product = np.stack([np.outer(row, col)/100 for row, col in x]).reshape(2, 9)
    np.testing.assert_allclose(f[:2, 22:27]*50+75, product[:, [1, 3, 4, 5, 7]])
    m, a, b, c = (20*f[:2, 14:18]).T
    expected = corners - product[:, [0, 2, 6, 8]]
    reconstructed = np.column_stack([m-a-b+c, m-a+b-c, m+a-b-c, m+a+b+c])
    np.testing.assert_allclose(reconstructed, expected)
    np.testing.assert_array_equal(f[:, 35], [-1., 1., -1., 1.])
    np.testing.assert_array_equal(f[1, 31:33], [0., 0.])
    np.testing.assert_allclose(f[:2, 29:31]*25., x[:, :, 0]-2*x[:, :, 1]+x[:, :, 2])


def test_reject_hidden_measurements_or_bad_scope():
    x, corners, scope = sample()
    for c, h in [(np.ones((2, 9)), scope), (corners, np.array([0., 3.])),
                 (corners*np.nan, scope), (corners[:1], scope)]:
        with pytest.raises(ValueError):
            slopes.design(x, c, h)


def test_zero_weights_with_perfectly_linear_product_and_slope_terms():
    x = np.array([[[90., 80., 70.], [85., 75., 65.]]])
    product = np.outer(x[0, 0], x[0, 1])/100.
    # m = 10, a = 2, b = 3 and c = 7. Middle coordinates are exactly zero.
    d = product[::2, ::2].reshape(1, 4)+np.array([[12., 4., 2., 22.]])
    fixed = slopes.predict(x, d, np.ones(1), [], 'fixed')
    target = product.ravel()[[1, 3, 4, 5, 7]]+8.5+.65*np.array([-2., -3., 0., 3., 2.])
    np.testing.assert_allclose(fixed[0], target)


def test_axis_order_symmetry_and_repeatable_fit():
    torch.set_num_threads(1)
    x, corners, scope = sample()
    grid = np.full((2, 3, 3), 60.)
    grid[:, ::2, ::2] = corners.reshape(2, 2, 2)
    labels = ['a', 'b']
    for mode in slopes.REFITS:
        states = slopes.fit(x, grid, scope, labels, mode, seeds=[0], snapshots=(1, 2))
        assert len(states) == 2
        pred = slopes.predict(x, corners, scope, states, mode)
        alt = slopes.predict(x[::-1, ::-1], corners[::-1, [0, 2, 1, 3]], scope[::-1],
                             states, mode)
        np.testing.assert_allclose(pred, alt[::-1, [1, 0, 2, 4, 3]], atol=1e-10)
        assert np.isfinite(pred).all() and pred.min() >= 0. and pred[0].max() <= 100.
    again = slopes.fit(x, grid, scope, labels, 'conditional', seeds=[0], snapshots=(1, 2))
    np.testing.assert_array_equal(pred, slopes.predict(x, corners, scope, again, 'conditional'))
    rotated = slopes.predict(x, corners, scope, again, 'rotated')
    assert not np.array_equal(rotated, pred)


def test_projection_and_rotating_only_the_visible_product_gaps():
    x = np.full((2, 2, 3), 110.)
    corners = np.tile([123., 131., 135., 145.], (2,1))
    scope = np.array([0., 1.])
    fixed = slopes.predict(x, corners, scope, [], 'fixed')
    np.testing.assert_array_equal(fixed[0], [100.]*5)
    assert fixed[1].min() > 100.
    x, c, h = sample()
    p = (x[:, 0, ::2, None]*x[:, 1, None, ::2]/100.).reshape(2, 4)
    changed = p+(c-p)[:, ::-1]
    states = [slopes.network().state_dict()]
    np.testing.assert_allclose(slopes.predict(x, c, h, states, 'rotated'),
                               slopes.predict(x, changed, h, states, 'conditional'))
