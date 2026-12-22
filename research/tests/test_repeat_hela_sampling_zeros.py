import numpy as np

from repeat_hela_sampling_zeros import gamma_poisson_zero, mixture_median


def test_dispersed_counts_keep_more_zeros_than_poisson_with_same_mean():
    mean = np.array([0., 1., 10.])
    np.testing.assert_allclose(gamma_poisson_zero(mean, 1., 1.), 1 / (1 + mean))
    np.testing.assert_allclose(gamma_poisson_zero(mean, 1., np.inf), np.exp(-mean))
    assert np.all(gamma_poisson_zero(mean[1:], 1., .2) > np.exp(-mean[1:]))


def test_two_part_median_uses_generalized_inverse_and_can_return_exact_zero():
    positive = np.tile([.1, .2, .3, .4], (4, 1))
    weights = np.array([0., .4, .5, 1.])
    np.testing.assert_allclose(mixture_median(weights, positive), [.2, .1, 0., 0.])
