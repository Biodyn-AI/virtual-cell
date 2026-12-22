import numpy as np

from repeat_hela_chicago_retention import chicago_features, permuted_donors


def test_six_hour_projection_handles_missing_and_increasing_concentrations():
    training = np.array([[-1., -1.], [1., 1.]])
    measurements = np.array([[-1., np.nan], [1., 1.], [np.nan, np.nan]])
    features = chicago_features(np.full(3, .4), measurements, training)
    np.testing.assert_array_equal(features[:, 2:4], [[1, 0], [1, 1], [0, 0]])
    np.testing.assert_allclose(features[:, -1], [.4 * 2 ** (-.98 * 3), .4, .4])
    assert features.shape == (3, 5)


def test_permutation_is_gene_level_bijective_and_independent_of_row_order():
    genes = np.array(['g%03d' % i for i in range(44)] + ['g003', 'g030'])
    initial = np.r_[np.arange(44) / 100, .035, .31]
    donors = permuted_donors(genes, initial)
    mapping = dict(zip(genes, donors))
    assert set(mapping.values()) == set(genes)
    assert all(gene != donor for gene, donor in mapping.items())
    assert donors[3] == donors[-2] and donors[30] == donors[-1]
    np.testing.assert_array_equal(donors, permuted_donors(genes[::-1], initial[::-1])[::-1])
