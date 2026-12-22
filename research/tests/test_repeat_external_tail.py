"""Only measurements above the last finite threshold can change top-bin medians."""
import numpy as np
import pytest

from scripts.repeat_external_tail import medians, decompose, compare


def test_tail_median_uses_exact_conditional_fraction():
    # Last grid jump is the unknown upper tail. Reference values there have equal mass.
    cdf = np.zeros((2, 3, 2, 64), dtype=np.float32)
    cdf[0, 1:, 0, -1] = [.25, .48]
    cdf[1, 0, :, -1] = .5
    cdf[1, 1, :, 3:] = .6
    refs = np.array([[0, 0], [1, 0], [1851, 0], [1910, 1], [3040, 7], [5000, 8]])
    base, corrected = medians(cdf, refs)
    assert base[0, :, 0].tolist() == [2048, 2048, 2048]
    assert corrected[0, :, 0].tolist() == [3040, 1910, 1910]
    assert corrected[1, :, 0].tolist() == [1851, 3, 3040]
    assert np.array_equal(base[..., 1], corrected[..., 1])


def test_excess_is_unavoidable_for_a_bound():
    actual = np.array([[5000, 7000], [400, 40]], dtype=np.uint32)
    base = np.array([[[2048, 1010], [300, 30]], [[1900, 700], [30, 200]]])
    raw, excess = decompose(base, actual)
    np.testing.assert_array_equal(raw, np.abs(base-actual.astype(float)).mean(1))
    np.testing.assert_array_equal(excess, [1476, 2476])


def test_bad_input():
    with pytest.raises(ValueError):
        medians(np.zeros((1, 2, 2, 64)), np.zeros((5, 3), dtype=int))
    with pytest.raises(ValueError):
        medians(np.zeros((2, 1, 2, 64)), -np.ones((4, 2), dtype=int))


def test_equal_treatment_and_no_dropping_originals():
    raw = np.array([[3., 1.], [3., 2.], [5., 3.]])
    added = np.array([[3., 1.], [1., 1.], [2., 1.]])
    contrasts = compare(raw, added, ['model', 'matched'], 219)
    assert contrasts['all']['competitors'] == 3
    assert contrasts['all']['winner'] == 'matched'
    assert contrasts['own']['gain'] == 1.
    assert contrasts['extended']['winner'] == 'tail_model'
