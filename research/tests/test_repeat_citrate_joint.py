"""Verify the bounded joint precursor weights and full-donor exclusion."""
import numpy as np
import pytest

from scripts.repeat_citrate_joint import forecast
from scripts.repeat_citrate_mass import forecast as single


def example():
    rng = np.random.default_rng(42)
    donors = np.arange(30)//3
    x = rng.random((30, 17))
    mass = rng.uniform(.002, .2, 30)
    p = rng.dirichlet(np.ones(6), (30, 3))
    y = np.einsum('ijk,j->ik', p, [.2, .5, .1])+.2/6.
    return x, y, p, mass, donors, donors == 0


def test_identifiable_weights_and_boundary_controls():
    x, y, p, mass, d, held = example()
    estimate, w = forecast(x, y, p, mass, d, held)
    np.testing.assert_allclose(w, [.2, .5, .1], atol=1e-10)
    np.testing.assert_allclose(estimate, y[held], atol=1e-10)
    _, b = forecast(x, y, p, mass, d, held, mode='full_weight')
    assert b.sum() == pytest.approx(1.)
    assert b.min() >= 0.
    _, c = forecast(x, y, p, mass, d, held, mode='endpoints')
    assert c[0] == 0.
    assert c.sum() <= 1.+1.e-10
    _, empty = forecast(x, y, p, mass, d, held, mode='no_profile')
    np.testing.assert_array_equal(empty, np.zeros(3))


def test_single_matches_mass_quadratic_and_held_labels_are_irrelevant():
    x, y, p, mass, d, held = example()
    earlier, b = single(x, y, p[:, 0], mass, d, held, robust=False)
    q, c = forecast(x, y, p, mass, d, held, mode='single')
    np.testing.assert_allclose(q, earlier, atol=1.e-10)
    np.testing.assert_allclose(c, [b, 0., 0.], atol=1.e-10)
    baseline, _ = forecast(x, y, p, mass, d, held)
    y[held] = np.nan
    np.testing.assert_array_equal(baseline, forecast(x, y, p, mass, d, held)[0])
    with pytest.raises(ValueError):
        forecast(x, y, p, mass, d, np.arange(len(d)) == 1)


def test_duplicate_profiles_and_constant_features_are_valid():
    x, y, p, mass, d, held = example()
    p[:] = p[:, :1]
    q, w = forecast(x*0., p[:, 0], p, mass, d, held)
    np.testing.assert_allclose(q, p[held, 0], atol=1.e-10)
    assert w.sum() == pytest.approx(1.)
    assert w.min() >= 0.
