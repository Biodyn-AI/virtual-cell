import numpy as np
import pytest
from scipy.special import expit, ndtr, ndtri

from scripts.repeat_percentile_state_copula import category_logits, latent_variance


def test_normal_rank_moments_by_gaussian_quadrature():
    node, weight = np.polynomial.hermite.hermgauss(80)
    weight /= np.sqrt(np.pi)
    for v in (0., .3, .7, .97):
        m = node*np.sqrt(2*v)
        ranks = ndtr(m[:, None]+node[None, :]*np.sqrt(2*(1-v))) @ weight
        np.testing.assert_allclose(ranks, ndtr(m/np.sqrt(2-v)), atol=1.e-12, rtol=0.)
        empirical = weight @ (ranks-.5)**2
        assert latent_variance(empirical) == pytest.approx(v, abs=1.e-12)


def test_ties_contribute_to_the_lower_category():
    y = np.tile([5, 6], (128, 1))
    y[:90, 1] = 5
    p = np.full((27, 2), .5)
    logits = category_logits(p, y, np.array([5, 5]))
    expected = (np.array([.5, 38.5]))/129.
    np.testing.assert_allclose(expit(logits), np.tile(expected, (27, 1)), atol=1.e-12)
    np.testing.assert_array_equal(category_logits(p, y, np.array([5,5]), median=True), 0.)


def test_fixed_variance_and_median_threshold_follow_the_formula():
    p = np.array([[.3, .2], [.4, .55], [.66, .7]])
    x = np.arange(256).reshape(128, 2)
    cut = np.array([120.,130.])
    logits = category_logits(p, x, cut, fixed=True)
    threshold = ndtri((np.sum(x<=cut, axis=0)+.5)/129.)
    np.testing.assert_allclose(expit(logits), ndtr((np.sqrt(1.5)*ndtri(p)-threshold)/np.sqrt(.5)))


def test_extreme_ranks_are_bounded_and_invalid_arrays_rejected():
    y = np.zeros((128, 2), dtype=int)
    cut = np.zeros(2)
    p = np.array([[0., 1.], [1., 0.]])
    assert np.abs(category_logits(p, y, cut)).max() == 8.
    assert latent_variance(.25) == pytest.approx(.98)
    for p0, y0 in [(p, y[:-1]), (p+1., y), (p*np.nan, y), (p, y-1)]:
        with pytest.raises(ValueError):
            category_logits(p0, y0, cut)
