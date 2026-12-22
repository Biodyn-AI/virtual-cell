import numpy as np
import pytest

from scripts import repeat_external_match as model


def test_profile_ignores_order_and_is_finite_with_constant_channels():
    rng = np.random.default_rng(42)
    x = rng.integers(10, size=(128, 7))
    q = rng.integers(40, size=(768, 7))
    x[:, 2] = q[:, 2] = 0
    before = model.profile(x, q)
    np.testing.assert_allclose(before, model.profile(x[::-1], q[::-1]), atol=1e-10)
    assert np.isfinite(before).all()
    assert before.shape == (63,)
    assert not np.array_equal(before, model.profile(x[:16], q))
    with pytest.raises(ValueError):
        model.profile(x[:, :6], q)
    with pytest.raises(ValueError):
        model.profile(x[:64], q)


def test_weighting_favors_nearby_laboratory_and_falls_back_when_remote():
    profiles = [np.full((n, 63), a) for n, a in zip((19, 17, 18, 30), (0., 1., 1., 1.))]
    mass = model.similarity(np.zeros(63), profiles)
    assert mass[0] > .6
    np.testing.assert_allclose(mass[1:], mass[1])
    assert mass.min() > 0 and np.isclose(mass.sum(), 1)
    np.testing.assert_allclose(model.similarity(np.full(63, 90.), profiles), .25)


def test_weights_match_exact_conditional_optimum_with_symmetric_rivals():
    # For 14 equal, uncorrelated experts the optimal simplex coefficients are uniform.
    grams = np.tile(np.eye(14), (4, 6, 1, 1))
    w = model.weights(grams, np.ones(4) / 4)
    np.testing.assert_allclose(w, np.full((6, 14), 1 / 14), atol=1e-7)
    grams[0, 0, 3, 3] = .01
    w = model.weights(grams, np.array([.85, .05, .05, .05]))
    assert w[0, 3] > w[1, 3] > 1/14 and np.all(w >= 0)
    np.testing.assert_allclose(w.sum(1), 1.)
    with pytest.raises(ValueError):
        model.weights(grams, np.array([0., .1, .1, .1]))
