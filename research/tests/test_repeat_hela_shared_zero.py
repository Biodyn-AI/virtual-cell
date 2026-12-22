import numpy as np

from repeat_hela_shared_zero import fit_shared_occupancy, occupancy_probability


def test_common_shape_has_separate_laboratory_scales_and_correct_poisson_mixture():
    exposure = np.array([1., 1., 2., 2.])
    groups = np.array([0, 1, 0, 1])
    probs = occupancy_probability(np.log(exposure), groups, [0., np.log(2.), 0.], 'gamma')
    np.testing.assert_allclose(probs, [1 / 2, 1 / 3, 1 / 3, 1 / 5])


def test_shared_likelihood_fit_is_unchanged_when_rows_are_reversed():
    exposure = np.tile(np.linspace(-4., 4., 24), 2)
    groups = np.repeat([0, 1], 24)
    zero = np.r_[np.arange(24) % 4 == 0, np.arange(24) % 6 == 0]
    fitted = fit_shared_occupancy(exposure, groups, zero, 'gamma')
    reversed_fit = fit_shared_occupancy(exposure[::-1], groups[::-1], zero[::-1], 'gamma')
    np.testing.assert_allclose(occupancy_probability(exposure, groups, fitted, 'gamma'),
                               occupancy_probability(exposure, groups, reversed_fit, 'gamma'), atol=1e-5)
