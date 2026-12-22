import numpy as np
from scripts.systems_protein_clocks_coverage import stratify


def test_pattern_median_excludes_held_chromosome():
    native = np.array([4., 9., 7., 8., 32., 16., np.nan])
    group = np.array([1, 1, 1, 2, 3, 3, 2])
    pattern = np.array([1, 1, 2, 1, 1, 4, 1])
    median = np.array([11., 11., 11., 9., 12., 10., np.nan])
    output, missing = stratify(native, group, pattern, median)
    np.testing.assert_allclose(output, [16., 16., 11., 9., 8., 10., np.nan])
    assert np.flatnonzero(missing).tolist() == [2, 5]
    native[:3] *= 10000
    np.testing.assert_equal(stratify(native, group, pattern, median)[0][:3],output[:3])
