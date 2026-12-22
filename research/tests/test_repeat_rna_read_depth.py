import numpy as np

from scripts.repeat_rna_read_depth import thin_counts


def test_nested_draws_preserve_reads_and_all_positive_libraries():
    original = np.array([[8, 8], [0, 0], [1, 2], [12, 21], [0, 9]])
    generator = np.random.default_rng(42)
    medium = thin_counts(original, 12, generator)
    low = thin_counts(medium, 4, generator)
    np.testing.assert_equal(low[:, 1], [4, 0, 2, 4, 4])
    np.testing.assert_equal(low[[0, 1, 2, 4], 0], [4, 0, 1, 0])
    assert np.all(low[:, 0] <= medium[:, 0])
    assert np.all(low[:, 1] - low[:, 0] <= medium[:, 1] - medium[:, 0])
    np.testing.assert_equal(thin_counts(original, 99, generator), original)
