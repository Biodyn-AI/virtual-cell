"""Synthetic six-bit distributions with known interaction orders and optima."""
import numpy as np
import pytest

from scripts import repeat_six_orders as orders


def test_block_grams_reconstruct_the_full_brier_quadratic():
    rng = np.random.default_rng(42)
    original = rng.dirichlet(np.ones(64), size=(3, 17))
    codes = rng.integers(64, size=17)
    grams = orders.gram(original * 1.000004, codes)
    assert grams.shape == (3, 3, 3)
    errors = (original - np.eye(64)[codes]).reshape(3, -1)
    np.testing.assert_allclose(grams.sum(0), errors @ errors.T / 17, atol=1e-14)
    weights = np.array([.2, .5, .3])
    pooled = orders.predict(original, np.tile(weights, (3, 1)))
    np.testing.assert_allclose(pooled, np.einsum('e,enc->nc', weights, original), atol=1e-14)


def test_one_pair_and_higher_contrasts_are_selected_separately():
    # Each expert perturbs only one Walsh axis of a uniform distribution.
    signs = np.array([[(-1)**((j & subset).bit_count()) for j in range(64)]
                      for subset in (32, 5, 15)])
    experts = (1+.2*signs[:, None, :])/64
    expected = (1+.2*signs.sum(0))/64
    np.testing.assert_allclose(orders.predict(experts, np.eye(3))[0], expected, atol=1e-15)
    grams = orders.gram(experts, np.array([0]))
    # An unperturbed contrast contributes 1/64 when observing pattern zero.
    expected_loss = (np.array([6, 15, 42])[:, None] - np.eye(3)*(1-.8**2))/64
    np.testing.assert_allclose(grams.diagonal(axis1=1, axis2=2), expected_loss, atol=1e-15)


def test_penalty_units_and_pooling():
    sizes = np.array([1., 2., 4.])
    grams = sizes[:, None, None] * np.eye(3)
    prior = np.array([.5, .5, 0.])
    separate = orders.fit(grams, .5)
    expected = (sizes[:, None]/3 + .5*prior) / (sizes[:, None]+.5)
    np.testing.assert_allclose(separate, expected, atol=1e-13)
    common = orders.fit(grams, .5, pooled=True)
    expected = (sizes.sum()/3 + 1.5*prior) / (sizes.sum()+1.5)
    np.testing.assert_allclose(common, np.tile(expected, (3, 1)), atol=1e-13)
    # A singular Gram with a vertex minimum needs no extra penalty.
    vertex = np.tile(np.outer([1., 2., 0.], [1., 2., 0.]), (3, 1, 1))
    np.testing.assert_allclose(orders.fit(vertex, 0.), np.tile([0., 0., 1.], (3, 1)), atol=1e-13)


def test_euclidean_projection_after_combining_conflicting_orders():
    p = orders.predict(np.eye(64)[[0, 63, 63]][:, None], np.eye(3))[0]
    # Starting at point mass 63, swap its six single-bit contrasts to those of 0.
    raw = np.eye(64)[63] + np.array([(6-2*j.bit_count())/32 for j in range(64)])
    assert raw.min() < 0 and p.min() >= 0
    np.testing.assert_allclose(p.sum(), 1.)
    # Projection subtracts a common offset on every active coordinate.
    shift = raw[p > 0] - p[p > 0]
    np.testing.assert_allclose(shift, shift[0], atol=1e-15)
    assert raw[p == 0].max() <= shift[0]+1e-15


def test_invalid_inputs():
    p = np.full((3, 1, 64), 1/64)
    for bad in (p[:2], p*.99, -p, p*np.nan):
        with pytest.raises(ValueError):
            orders.gram(bad, [0])
    for bad in ([-1], [64], [.5], [0, 0]):
        with pytest.raises(ValueError):
            orders.gram(p, bad)
    g = orders.gram(p, [0])
    for bad, strength in ((g[:2], 0), (g, -.1), (g, np.nan), (-g, .1), (g*np.nan, .1)):
        with pytest.raises(ValueError):
            orders.fit(bad, strength)
    for bad in (np.eye(3)[:2], -np.eye(3), np.eye(3)*2, np.eye(3)*np.nan):
        with pytest.raises(ValueError):
            orders.predict(p, bad)
