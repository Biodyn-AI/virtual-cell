import numpy as np
from scripts import division1132_score as score


def test_frozen_field_and_reselection_on_deletions():
    w = np.array([[.5, .5], [0., 1], [1., 0.]])
    archived = np.array([.50, .21, .29])
    extra = np.array([[.2, .8], [.9, .4]])
    combined = score.minimum(w, archived, extra)
    np.testing.assert_allclose(combined, [.50, .21, .20])


def test_class_error_sums_to_unconditional_brier():
    field = np.array([1, 1, 1, 2])
    y = np.array([1, 0, 0, 1])
    p = np.array([.2, .3, .7, .8])
    parts = score.decompose(field, y, p)
    np.testing.assert_allclose(parts['split'], (.64/3+.04)/2)
    np.testing.assert_allclose(sum(parts.values()), ((.64+.09+.49)/3+.04)/2)
