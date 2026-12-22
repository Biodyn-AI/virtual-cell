import numpy as np

from scripts.repeat_rna_anchor_comparison import paired_gain


def test_uses_the_same_chromosomes_and_omits_zero_depth():
    chrom = np.array([3, 3, 8, 8])
    observations = np.array([[0, 3], [2, 4], [3, 3], [0, 0]])
    exact = np.array([0., .5, 1., 0.])
    offset = np.array([.25, .75, .75, 1.])
    result = paired_gain(chrom, observations, exact, offset)
    assert result["genes"] == 3 and result["chromosomes"] == 2
    np.testing.assert_allclose([result["gain"], *result["interval"]], .25)
    reverse = paired_gain(chrom[::-1], observations[::-1], offset[::-1], exact[::-1])
    np.testing.assert_allclose([reverse["gain"], *reverse["interval"]], -.25)
