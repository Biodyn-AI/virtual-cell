import numpy as np
from scripts import live1136


def test_best_mixture_recovers_interior_and_boundary():
    for x, expected in [(np.array([-2., 1., 1.]), 0.), (np.array([3., 1., 1.]), 1.)]:
        b = live1136.best(np.outer(x, x), ['a', 'b', 'c'])
        np.testing.assert_allclose(b['loss'], expected, atol=1e-14)
        assert 0 <= b['first_weight'] <= 1


def test_weighted_gram_counts_both_coordinates_and_groups():
    errors = np.array([[[1, 0], [1, 0]], [[0, 0], [0, 0]], [[1, 2], [1, 2]]])
    g = live1136.grams(errors, np.array(['a', 'a', 'b']), np.array([1, 1, 1]))
    np.testing.assert_allclose(g, [[[1.5, 2], [2, 4]]])
