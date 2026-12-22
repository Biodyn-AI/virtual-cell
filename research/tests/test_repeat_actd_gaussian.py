import numpy as np
from repeat_actd_gaussian import squared_distances, residual_gp


def test_squared_distance_matches_explicit_vector_differences():
    x = np.array([[3., 1.], [1., 2.], [0., 0.]])
    q = np.array([[2., 2.], [3., 1.]])
    expected = ((x[:, None, :] - q[None, :, :]) ** 2).sum(axis=2)
    np.testing.assert_allclose(squared_distances(x, q), expected)


def test_larger_noise_reduces_influence_of_one_extreme_measurement():
    x = np.array([[-1.], [0.], [1.]])
    d = squared_distances(x, x)
    fixed = residual_gp(d, d, [0., 3., 0.], [1., 1., 1.], .6, .1)
    variable = residual_gp(d, d, [0., 3., 0.], [1., 50., 1.], .6, .1)
    assert 0 < variable[1] < fixed[1]


def test_constant_residual_is_preserved_including_far_queries():
    x = np.array([[0.], [1.]])
    q = np.array([[30.]])
    got = residual_gp(squared_distances(x, x), squared_distances(x, q), [2., 2.], [1., 1.], .6, .1)
    np.testing.assert_allclose(got, [2.])
