import numpy as np
from repeat_hspc_sister_models import empirical_survival, horizon_labels, normalize_survival


def test_kaplan_meier_retains_early_censors_and_tied_events():
    s = empirical_survival(np.array([1.,2.,2.,5.]), [0,1,1,0], [1,1,1,1], [1,2,3])
    np.testing.assert_allclose(s,[1,1/3,1/3])


def test_horizon_labels_do_not_turn_brief_followup_into_nondivision():
    known, positive = horizon_labels(np.array([1.,4.,8.,12.]), np.array([0,1,1,0]), 6)
    assert list(known) == [False,True,True,True]
    assert list(positive) == [False,True,False,False]


def test_numerical_rivals_issue_valid_probability_curves():
    np.testing.assert_array_equal(normalize_survival([[.6,.7,.2,-.01]]),[[.6,.6,.2,0]])


def test_constant_exponential_rate_keeps_censored_time_in_risk_set():
    from repeat_hspc_sister_models import constant_survival

    duration = np.array([4., 8.])
    extrapolated = constant_survival(duration, np.array([1., 0.]), np.ones(2), [2., 6.])
    np.testing.assert_allclose(extrapolated, np.exp(-np.array([2., 6.]) / 12.))
