"""Known optimal combinations and whole-cohort omission for the count ensemble."""
import numpy as np
import pytest
from scipy.optimize import minimize
from scripts.repeat_five_simplex import (
    simplex, weight_bank, select, normalize, combine, choose, expand_products,
)


def test_diagonal_closed_form_and_boundary():
    cost = np.diag([.01, .5, 2., 2.])
    weights, gap = simplex(cost)
    expected = 1 / cost.diagonal()
    np.testing.assert_allclose(weights, expected/expected.sum(), atol=1e-11)
    assert gap < 1e-9
    weights, gap = simplex(np.array([[.1, .2], [.2, 1.]]))
    np.testing.assert_allclose(weights, [1., 0.], atol=1e-11)
    assert gap < 1e-9


def test_solver_against_constrained_optimizer_with_near_duplicates():
    rng = np.random.default_rng(514)
    x = rng.normal(size=(11, 37))
    x[1] = x[3]
    x[2] = .999*x[3] + .001*x[0]
    gram = x @ x.T / 37 + np.eye(11)*1e-5
    w, gap = simplex(gram)
    oracle = minimize(lambda v: v @ gram @ v, np.full(11, 1/11), method='SLSQP',
                      jac=lambda v: 2*gram@v, constraints=dict(type='eq', fun=lambda v: v.sum()-1),
                      bounds=[(0, 1)]*11, options=dict(ftol=1e-14, maxiter=500))
    assert oracle.success
    assert abs(w @ gram @ w - oracle.fun) < 1e-10
    assert gap < 1e-9 and np.min(w)>=0 and w.sum()==pytest.approx(1.)


def example():
    rng = np.random.default_rng(313)
    x = rng.normal(size=(6, 6, 5, 40))
    x[:, 0, 1] *= .1
    x[:, 3, 3] *= .1
    return x @ x.swapaxes(-1,-2) / 40


def test_reference_normalization_and_fixed_tie_order():
    grams = example()
    scaled = normalize(grams, 0)
    np.testing.assert_allclose(scaled[:, :, 0, 0], 1.)
    np.testing.assert_allclose(scaled, normalize(grams*np.arange(1,7)[:, None, None, None], 0))
    losses = {(1., .01): .99, (0., .00001): .99, (0., .01): .99+1e-13, (.5, .001): .99}
    assert choose(losses)==(0., .01)


def test_no_cohort_leakage_and_inner_training_errors():
    grams = example()
    allowed = [0, 1, 3, 4]
    weights, record = select(grams, 2, allowed, 0)
    grams[2] = np.nan
    omitted, replay = select(grams, 2, allowed, 0)
    np.testing.assert_array_equal(weights, omitted)
    assert record == replay and len(record['inner']) == 12
    np.testing.assert_allclose(weights.sum(1), 1.)
    assert np.all(weights[:,2] == 0)
    assert weights[0].argmax()==1 and weights[3].argmax()==3
    assert record['max_gap'] < 1e-9
    other = np.delete(grams, 2, axis=0)
    equivalent, inner = select(other, None, allowed, 0)
    np.testing.assert_array_equal(equivalent, weights)
    assert record['inner'] == inner['inner']


def test_mean_and_marker_only_controls_use_distinct_objectives():
    averaged = normalize(example(), 0).mean(0)
    tied, _ = weight_bank(averaged, 0., .0001)
    different, _ = weight_bank(averaged, 1., .0001)
    np.testing.assert_array_equal(tied, np.tile(tied[0], (6, 1)))
    assert np.linalg.norm(different[0]-different[3]) > .8
    for j in range(6):
        w, _ = simplex(averaged[j] + np.eye(5)*.0001)
        np.testing.assert_allclose(different[j], w, atol=1e-10)


def test_extended_errors_match_direct_forecast_mixing():
    rng = np.random.default_rng(88)
    cdf = rng.dirichlet(np.ones(65), size=(9, 17)).cumsum(-1)[..., :-1]
    truth = rng.random((17,64))
    weights = rng.dirichlet(np.ones(9), size=3)
    raw = (cdf - truth).reshape(9, -1)
    new = combine(cdf, weights)
    assert np.all(np.diff(new, axis=-1)>=0)
    residual = (np.concatenate((cdf,new)) - truth).reshape(12,-1)
    np.testing.assert_allclose(expand_products(raw @ raw.T, weights), residual @ residual.T, atol=1e-10)
    with pytest.raises(ValueError):
        combine(cdf, weights*.5)


def test_negative_weights_and_invalid_cost_rejected():
    with pytest.raises(ValueError):
        simplex(np.array([[1., 3.], [1., 1.]]))
    with pytest.raises(ValueError):
        simplex(np.array([[1., 3.], [3., 1.]]))
    with pytest.raises(ValueError):
        combine(np.ones((2, 8, 64)), np.array([[-.1, 1.1]]))
