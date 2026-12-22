import numpy as np
import pytest

from scripts.repeat_percentile_affine import combine, historical, weights


def example():
    rng = np.random.default_rng(252)
    residual = rng.normal(0., .1, (4, 192))
    p = rng.random((4, 12, 6))
    return residual, p


def test_source_only_weights_match_equality_constrained_least_squares():
    residual, p = example()
    gram = residual @ residual.T/residual.shape[1]
    coef = weights(gram, p, 2, penalty=1e-6, anchor=.15)
    x = p.reshape(4, -1).T
    design = np.vstack((residual.T/192**.5, (x-x[:, [2]])*(.15/72)**.5, np.eye(4)*.001))
    reduced = design[:, 1:]-design[:, [0]]
    expected = np.linalg.lstsq(reduced, -design[:, 0], rcond=None)[0]
    np.testing.assert_allclose(coef, np.r_[1-expected.sum(), expected], atol=1e-11, rtol=0.)


def test_leave_one_cohort_out_and_equal_study_weight():
    rng = np.random.default_rng(7)
    residual = [rng.normal(size=(n, 4, 8)) for n in (3, 5, 7)]
    by_site = {k:a @ a.transpose(0, 2, 1)/8 for k,a in enumerate(residual)}
    mean = historical(by_site, 1)
    np.testing.assert_allclose(mean, .5*(by_site[0].mean(0)+by_site[2].mean(0)))
    by_site[1][:] = np.nan
    np.testing.assert_array_equal(mean, historical(by_site, 1))
    with pytest.raises(ValueError):
        historical(by_site, 3)


def test_forecast_clipping_cell_symmetry_and_identical_predictors():
    _, p = example()
    coefficients = np.array([3., 0., -2., 0.])
    estimate = combine(p, coefficients)
    np.testing.assert_array_equal(estimate, combine(p[:, ::-1], coefficients)[::-1])
    np.testing.assert_allclose(estimate, np.clip(3*p[0]-2*p[2], 0., 1.))
    same = np.repeat(p[:1], 4, axis=0)
    w = weights(np.ones((4, 4)), same, 0)
    np.testing.assert_allclose(w, np.full(4, .25), atol=1e-9)
    np.testing.assert_allclose(combine(same, w), p[0])
    with pytest.raises(ValueError):
        combine(p, np.ones(4))


def test_unanchored_weights_do_not_use_receiver_and_invalid_values_fail():
    residual, p = example()
    gram = residual @ residual.T
    np.testing.assert_array_equal(weights(gram, p, 0, anchor=0.), weights(gram, 1-p, 2, anchor=0.))
    with pytest.raises(ValueError):
        weights(gram, p, -1)
    with pytest.raises(ValueError):
        weights(gram, p, 1, penalty=0.)
    with pytest.raises(ValueError):
        weights(gram[:-1], p, 1)
