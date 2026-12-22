import numpy as np
from repeat_erythrocyte_oxygen_mixture import (
    clipped_expectation,
    conditional_fit,
    latent_field,
    mixture_forecast,
    observation_mass,
)


def test_rounded_readings_respect_sign_symmetry_and_censored_tails():
    centers = np.array([3.0, 0.0, 92.0])
    measured = np.array([0.0, 25.0, 100.0])
    left = observation_mass(measured, centers)
    assert np.all(left > 0)
    np.testing.assert_allclose(left, observation_mass(100 - measured, 100 - centers))
    np.testing.assert_allclose(
        clipped_expectation(centers) + clipped_expectation(100 - centers), 100
    )


def test_equal_gases_inherit_reference_only_with_a_persistent_component():
    gases = np.array([[28.0, 40, 7.4], [28.0, 40, 7.4]])
    field = latent_field(gases, gases, np.array([43.0, 70.0]))
    weights = np.zeros(18)
    weights[0] = 1
    estimate = mixture_forecast(field, weights)
    np.testing.assert_allclose(estimate[0], estimate[1])
    weights[:] = 0
    weights[1] = 1
    estimate = mixture_forecast(field, weights)
    assert 0 < estimate[0] < estimate[1] < 100


def test_conditional_fit_gives_uniform_prior_with_identical_conditional_evidence():
    evidence = np.array([[0.2, 0.9], [0.8, 0.1]])
    joint = evidence * np.array([[0.1], [0.3]])
    weights, diagnostics = conditional_fit(evidence, joint, np.ones(2))
    np.testing.assert_allclose(weights, [0.5, 0.5])
    assert diagnostics["success"]
