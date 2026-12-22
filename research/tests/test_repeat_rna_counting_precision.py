import numpy as np

from repeat_rna_counting_precision import fit_variance_floor, log_counting_variance


def test_log_rate_variance_matches_binomial_error_propagation():
    rate = np.array([.002, .15, .55, 1.5])
    depth = np.array([800., 40., 1000., 400.])
    pulse = 3.
    fraction = -np.expm1(-rate*pulse)
    inverse_derivative = 1/((1-fraction)*rate*pulse)
    expected = fraction*(1-fraction)/depth * inverse_derivative**2
    np.testing.assert_allclose(np.exp(log_counting_variance(np.log(rate), depth, pulse)), expected)
    np.testing.assert_allclose(
        log_counting_variance(np.log(rate), 2*depth, pulse),
        np.log(expected)-np.log(2.),
    )


def test_profiles_constant_and_pure_counting_endpoints_and_permutations():
    component = np.log(np.array([.25, 1., 1., 4.]))
    for noise, fraction in [(np.ones(4), 0.), (np.exp(component/2), 1.)]:
        predicted, weight = fit_variance_floor(component, noise, component[::-1])
        assert weight == fraction
        np.testing.assert_allclose(predicted, noise[::-1])

