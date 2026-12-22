"""Check the alternative loss against a second solver and the historical linear case."""
import numpy as np
import pytest

from scripts.repeat_citrate_blending import adjust
from scripts.repeat_citrate_mass import forecast


def sample():
    rng = np.random.default_rng(42)
    donors = np.array([3, 3, 4, 5, 6, 6, 6, 7, 8, 8, 9, 9])
    x = rng.random((len(donors), 17))
    x[:, 2] = 0.
    p = rng.dirichlet(np.ones(6), len(donors))
    y = .4*p+.6*rng.dirichlet(np.ones(6), len(donors))
    mass = rng.uniform(.002, .2, len(donors))
    return x, y, p, mass, donors, donors == 9


def test_squared_loss_recovers_previous_result_and_weighting_by_constant_mass():
    x, y, p, m, d, held = sample()
    expected, betas = adjust(np.sqrt(x), y, p[:, None], d, held)
    for mass, weighted in [(m, False), (m*0+.1, True)]:
        q, b = forecast(x, y, p, mass, d, held, weighted=weighted, robust=False)
        np.testing.assert_allclose(q, expected[:, 0], atol=2.e-6, rtol=0.)
        assert b == pytest.approx(betas[0], abs=2e-6)


def test_weighted_fit_keeps_held_labels_hidden_and_duplicates_equally_weighted():
    x, y, p, m, d, held = sample()
    q, b = forecast(x, y, p, m, d, held)
    assert 0. <= b <= 1.
    assert q.min() >= 0.
    np.testing.assert_allclose(q.sum(1), 1.)
    y[held] = np.nan
    np.testing.assert_array_equal(q, forecast(x, y, p, m, d, held)[0])
    idx = np.r_[np.arange(len(d)), np.flatnonzero(d == 6)]
    other, _ = forecast(x[idx], y[idx], p[idx], m[idx], d[idx], held[idx])
    np.testing.assert_allclose(q, other, atol=2.e-6, rtol=0.)
    with pytest.raises(ValueError):
        forecast(x, y, p, m, d, np.arange(len(d)) == 1)
    with pytest.raises(ValueError):
        forecast(x, y, p, m*0, d, held)


def test_constant_precursor_can_be_disabled_and_perfect_one_is_preserved():
    x, y, p, m, d, held = sample()
    unanchored, b = forecast(x, y, p, m, d, held, anchor=False)
    assert b == 0.
    np.testing.assert_array_equal(unanchored, forecast(x, y, p[::-1], m, d, held, anchor=False)[0])
    estimate, b = forecast(x, p, p, m, d, held)
    assert b == pytest.approx(1., abs=2.e-6)
    np.testing.assert_allclose(estimate, p[held], rtol=0., atol=2.e-6)
