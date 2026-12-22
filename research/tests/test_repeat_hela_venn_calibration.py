import numpy as np
from sklearn.isotonic import IsotonicRegression

from repeat_hela_venn_calibration import venn_pairs


def test_venn_pairs_equal_direct_refitting_including_tied_and_unseen_scores():
    score = np.array([3., 1., 1., 5., 2., 4., 4.])
    labels = np.array([1., 0., 1., 0., 0., 1., 1.])
    queries = np.array([1., 0., 4., 2.5, 6., 2.5])
    expected = []
    for q in queries:
        expected.append([IsotonicRegression().fit(np.r_[score, q], np.r_[labels, y])
                         .predict([q])[0] for y in (0., 1.)])
    np.testing.assert_allclose(venn_pairs(score, labels, queries), expected, atol=1e-14)
