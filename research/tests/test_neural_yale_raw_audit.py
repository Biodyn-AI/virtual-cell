from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.sparse import csc_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from neural_yale_raw_audit import independent_means


def test_audit_uses_excluded_rows_in_depth_and_aligns_targets():
    counts = csc_matrix([[2, 1, 1], [0, 2, 0], [2, 1, 0]])
    profiles, sizes = independent_means(counts, ['A', 'B', 'excluded'], ['NT', 'B', 'NT'],
                                        ['B', 'NT'], ['B', 'A'])
    np.testing.assert_array_equal(sizes, [1, 2])
    np.testing.assert_allclose(profiles, [[np.log1p(53912 / 2), np.log1p(53912 / 4)],
                                          [0, (np.log1p(53912 / 2) + np.log1p(53912)) / 2]])


def test_audit_rejects_ambiguous_raw_feature():
    with pytest.raises(ValueError, match='exactly one'):
        independent_means(csc_matrix([[1], [2]]), ['A', 'A'], ['NT'], ['NT'], ['A'])
