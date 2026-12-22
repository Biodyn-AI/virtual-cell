import numpy as np
from repeat_hspc_sister_clock import conditional_frailty, losses, shared_preparation


def test_private_exponential_clock_has_exact_residual_life():
    query = np.array([[12, 20, 2], [33, 55, 1]])
    predictions = shared_preparation(query, [np.log(20), 0, 0.3, 0, 0], 1)
    np.testing.assert_allclose(predictions, np.repeat([np.exp(-np.array([2,4,6,12])/20)], 2, axis=0))


def test_ordered_censored_likelihood_uses_only_completed_boundaries():
    survival = np.tile([0.75, 0.50, 0.25, 0.05], (6, 1))
    scores = losses(survival, np.array([1.,2.,3.,5.,8.,1.]), np.array([0,0,1,1,1,1]))
    np.testing.assert_allclose(np.exp(-scores), [1,.75,.25,.25,.25,.25])


def test_shared_preparation_survivor_is_finite_after_extremely_early_observations():
    pre = np.array([[0.5, 50, 2], [12, 20, 2], [125, 60, 1]])
    predictions = shared_preparation(pre, [np.log(30), 0.90, 0.4, .10, 0.1], 4)
    assert np.isfinite(predictions).all()
    assert ((predictions >= 0) & (predictions <= 1)).all()
    assert (np.diff(predictions, axis=1) <= 1e-12).all()


def test_independent_conditional_remaining_life_accounts_for_survival_to_landmark():
    age = np.array([20.,38.])
    s = conditional_frailty(age, scale=30, shape=2, variance=0)
    expected = np.exp(-((age[:,None] + [2,4,6,12])/30)**2 + (age[:,None]/30)**2)
    np.testing.assert_allclose(s, expected)
