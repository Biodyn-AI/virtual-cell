import numpy as np
from repeat_erk_curie_ode_replay import active_derivative, trajectory


def test_without_light_original_resting_reporter_is_stationary():
    p = np.ones(29)
    p[27] = 0.7
    baseline = np.array([0.7 / 1.7, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(active_derivative(baseline, p, 0.0), 0, atol=1e-14)
    observed = trajectory(p, 0.0, "BDF")
    np.testing.assert_allclose(observed, 0, atol=1e-8)


def test_two_stiff_solvers_agree_across_exact_light_discontinuity():
    p = np.ones(29)
    p[27] = 0.7
    a = trajectory(p, 1.0, "BDF")
    b = trajectory(p, 1.0, "Radau")
    np.testing.assert_allclose(a, b, atol=1e-6)
    assert a[0] == 0 and a[10] > 0


def test_original_31_column_posterior_uses_exact_29_derivative_parameters():
    from repeat_erk_curie_ode_replay import model_parameters

    row = np.arange(1.0, 32)
    short = model_parameters(row[:29])
    np.testing.assert_array_equal(model_parameters(row), short)
    assert short[27] == 0.7 * row[28]
    assert row[27] == 28
