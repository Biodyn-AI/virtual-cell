import numpy as np
from scipy.optimize._numdiff import approx_derivative
from scipy.stats import multivariate_normal

from repeat_rna_library_pool import conditional_rate, triplet_loss


def test_joint_and_difference_likelihoods_against_dense_gaussians():
    rng = np.random.default_rng(16)
    rates = rng.normal(size=(8, 3))
    shapes = rng.uniform(.15, 3., size=rates.shape)
    parameters = np.r_[.4, np.log([.8, .2, .4, .1, .9, .7, .2])]
    difference = np.array([[1., 0., -1.], [0., 1., -1.]])
    for prior in (True, False):
        losses = []
        for row, shape in zip(rates, shapes):
            covariance = np.diag(np.exp(parameters[2:5]) + np.exp(parameters[5:])*shape)
            if prior:
                distribution = multivariate_normal(np.full(3, parameters[0]), covariance+np.exp(parameters[1]))
                losses.append(-distribution.logpdf(row))
            else:
                distribution = multivariate_normal(np.zeros(2), difference @ covariance @ difference.T)
                losses.append(-distribution.logpdf(difference @ row))
        value, gradient = triplet_loss(parameters, rates, shapes, prior)
        np.testing.assert_allclose(value, np.mean(losses), rtol=1e-12)
        numerical = approx_derivative(lambda x: triplet_loss(x, rates, shapes, prior)[0], parameters)
        np.testing.assert_allclose(gradient, numerical, atol=2e-8)


def test_conditional_moments_and_swapping_input_libraries():
    y = np.array([[1., 2.], [2., 4.]])
    var = np.array([[.25, 1., 2.], [1., 2., 4.]])
    center, sd = conditional_rate(y, var, .5, 3.)
    for i, row in enumerate(y):
        covariance = np.diag(var[i]) + 3.
        cross = covariance[2, :2] @ np.linalg.inv(covariance[:2, :2])
        np.testing.assert_allclose(center[i], .5 + cross @ (row-.5))
        np.testing.assert_allclose(sd[i]**2, covariance[2, 2] - cross @ covariance[:2, 2])
    swapped = conditional_rate(y[:, ::-1], var[:, [1, 0, 2]], .5, 3.)
    np.testing.assert_allclose(swapped, (center, sd))
