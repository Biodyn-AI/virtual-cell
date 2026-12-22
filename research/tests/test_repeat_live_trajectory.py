"""Half-hour geometry and incidence controls on miniature causal histories."""
import numpy as np
import pytest

from scripts.repeat_live_trajectory import summarize, rotate, incidence, regularize


def direct(seq, mask):
    """Compute one example in ordinary chronological order."""
    out = []
    for j in range(4):
        new, old = seq[j:j+2]
        out.extend([new[0]-old[0], new[1]-old[1], np.linalg.norm(old[2:]-new[2:])])
    for end in (4, 8, 12, 16):
        if not mask[end]:
            out.extend([0.]*11)
            continue
        block = seq[end-4:end+1][::-1]
        a, b = block[:, 0], block[:, 1]
        steps = [np.linalg.norm(v[2:]-w[2:]) for v, w in zip(block, block[1:])]
        distance = np.linalg.norm(block[-1, 2:]-block[0, 2:])
        out.extend([1., a[-1]-a[0], b[-1]-b[0], a[-1]-max(a), b[-1]-min(b),
                    steps[-1]-steps[0], distance, np.mean(steps),
                    distance/max(1.e-8, sum(steps)), max(a)-min(a), max(b)-min(b)])
    return out


def test_direct_and_rotation_invariance():
    seq = np.random.default_rng(329).normal(size=(13, 17, 4))
    seq[:, 0, 2:] = 0.
    seq[0, :, 2:] = 0.
    mask = np.arange(17) <= np.arange(4, 17)[:, None]
    seq[~mask] = 0.
    expected = [direct(x, m) for x, m in zip(seq, mask)]
    np.testing.assert_allclose(summarize(seq, mask), expected, atol=1.e-6)
    seq[:, :, 2:] = seq[:, :, [3, 2]] * [-1., 1.]
    np.testing.assert_allclose(summarize(seq, mask), expected, atol=1.e-6)
    mask[-1, 8] = False
    with pytest.raises(ValueError):
        summarize(seq, mask)


def test_rotate_old_blocks_only_within_strata():
    extra = np.zeros((8, 56))
    extra[:, [12, 23]] = 1.
    extra[-1, 34] = 1.
    extra[:, [0, 24]] = np.arange(8)[:, None]
    field = np.array([3, 3, 7, 3, 7, 7, 3, 3])
    hours = np.array([2, 2, 2, 2, 2, 4, 2, 2])
    age = np.array([6, 8, 6, 7, 6, 6, 4, 6])
    shifted = rotate(extra, field, hours, age)
    np.testing.assert_array_equal(shifted[:, :23], extra[:, :23])
    np.testing.assert_array_equal(shifted[:, 23:], extra[[6, 1, 4, 0, 2, 5, 3, 7], 23:])


def test_repeated_labels_do_not_add_evidence():
    hours = np.arange(4., 7., .5)
    lag = np.array([4, 3, 2, 1, -1, 0])
    count, repeated, rate = incidence(hours, lag)
    assert (count, repeated, rate) == (1, 4, .5)
    risks = np.array([0., .2, 1.])
    np.testing.assert_allclose(regularize(risks, count, rate), (risks+32.)/65.)
    np.testing.assert_allclose(regularize(risks, repeated, rate), (4.*risks+32.)/68.)
    with pytest.raises(ValueError):
        incidence(hours[1:3], lag[1:3])
    with pytest.raises(ValueError):
        regularize(risks+1., count, rate)
