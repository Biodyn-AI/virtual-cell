import numpy as np

from repeat_erk_akt_original_45_fit import formulation, relaxation


def test_persistence_prior_recovers_exact_persistent_signal():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(120, 6))
    expected = x[:, 0]
    coefficients = relaxation(x, expected, np.ones(len(x)), True)
    assert np.allclose(coefficients, [1, 0, 0, 0], atol=1e-6)
    assert np.allclose(x[:, 4] + formulation(x) @ coefficients, expected)


def test_disabled_companion_removes_both_companion_coefficients():
    rng = np.random.default_rng(87)
    x = rng.normal(size=(90, 6))
    fit = relaxation(x, x[:, 0] + x[:, 1], np.ones(len(x)), False)
    assert np.all(fit[[1, 3]] == 0)
