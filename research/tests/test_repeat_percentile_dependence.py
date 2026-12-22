import numpy as np
import pytest
from scipy.special import softmax

from scripts.repeat_percentile_dependence import (
    objective, coefficients, mixture, reconcile, association, weights,
)
from scripts.repeat_percentile_state import margins


def test_loss_is_cross_entropy_and_gradient_matches_central_difference():
    rng = np.random.default_rng(42)
    for count in (2, 4):
        x = rng.normal(size=(30, 7))
        o = rng.normal(size=(30, count))
        y = rng.integers(0, count, 30)
        w = rng.dirichlet(np.ones(30))
        b = rng.normal(size=(7, count)).ravel()

        def value(a):
            p = softmax(o+x @ a.reshape(7, count), axis=1)
            return -w @ np.log(p[np.arange(30), y])+.0015*(a @ a)

        f, grad = objective(b, x, o, y, w)
        np.testing.assert_allclose(f, value(b))
        numerical = [(value(b+h)-value(b-h))/2.e-5 for h in np.eye(len(b))*1.e-5]
        np.testing.assert_allclose(grad, numerical, atol=1e-9)
        solution = coefficients(x, o, y, w)
        assert np.max(abs(objective(solution.ravel(), x, o, y, w)[1])) < 2e-6
        assert value(solution.ravel()) < value(np.zeros_like(b))


def test_optimal_three_model_pool_agrees_with_known_mixture():
    # The first and second models have opposite strengths. The third is dominated.
    p = np.array([[.9, .1, .1], [.1, .9, .1]])
    np.testing.assert_allclose(mixture(p, np.full(2, .5)), [.5, .5, 0.], atol=1e-6)
    with pytest.raises(ValueError):
        mixture(p, np.ones(2))


def test_reconciliation_preserves_margins_and_matches_requested_association():
    rng = np.random.default_rng(7)
    a = rng.uniform(.01, .99, (100, 2))
    h = np.linspace(-9, 9, len(a))
    p = reconcile(a, h)
    np.testing.assert_allclose(association(p), h.clip(-8., 8.), atol=1e-8)
    np.testing.assert_allclose(margins(p), a, atol=1e-13)
    np.testing.assert_allclose(reconcile(a, np.zeros(len(a)))[:, 3], a.prod(1))
    with pytest.raises(ValueError):
        reconcile(a, h[:-1])


def test_exclude_receiving_cohort_and_balance_every_person():
    sizes = {'train': [3, 5], 'second': [1], 'held': [0, 0]}
    w = weights(sizes, 'held')
    assert set(w) == {'train', 'second'}
    np.testing.assert_allclose(w['train'], np.r_[np.full(3, .25/3), np.full(5, .25/5)])
    np.testing.assert_allclose(w['second'], [.5])
    with pytest.raises(ValueError):
        weights(sizes, 'second')

def test_binary_fit_has_one_coefficient_per_input():
    # A balanced sample keeps a constant offset of zero unchanged.
    x = np.ones((4, 1))
    o = np.zeros_like(x)
    w = np.full(4, .25)
    y = np.array([0, 0, 1, 1])
    np.testing.assert_array_equal(coefficients(x, o, y, w), [[0.]])
    value, grad = objective(np.array([1.]), x, o, y, w)
    np.testing.assert_allclose(value, np.logaddexp(0., 1.)-.5+.0015)
    np.testing.assert_allclose(grad, 1./(1.+np.exp(-1.))-.5+.003)
