"""Direct checks of hidden-marker reliability estimated from paired examples."""
import numpy as np
import pytest

from scripts.repeat_percentile_reliability import measurements, interactions


def test_reliability_by_explicit_removal_and_counting_pairs():
    rng = np.random.default_rng(42)
    counts = rng.integers(0, 5, size=(4, 128, 6))
    counts[0, :, 3] = 0
    held = rng.random((4, 4, 128, 6))
    signals = measurements(counts, held)
    assert signals.shape == (4, 6, 12)
    for i, person in enumerate(counts):
        for j, channel in enumerate(person.T):
            pairs = sum((v == channel[k+1:]).sum() for k, v in enumerate(channel))
            p, _, q, y = held[i, :, :, j]
            a, d, r = (z*32/31 for z in ((q+p)/2-.5, q-p, y-(p+q)/2))
            expected = [(channel == 0).mean()-.25, pairs/(128*127/2)-.25,
                        25*(a**2).mean()-.5, 50*(a*r).mean(),
                        250*(d**2).mean(), 250*(d*r).mean()]
            np.testing.assert_allclose(signals[i,j,:6], np.clip(expected, -2., 2.))
        np.testing.assert_allclose(signals[i,:,6:], np.delete(signals, i, 0)[:,:,:6].mean(0))


def test_centering_and_marker_rotation():
    rng = np.random.default_rng(122)
    p = rng.random((12, 8, 6))
    s = rng.normal(size=(6, 12))
    shifted = interactions(p, np.roll(s, 1, axis=0))
    assert shifted.shape == (8, 6, 144)
    np.testing.assert_allclose(shifted.mean(0), 0., atol=1e-14)
    direct = np.concatenate([(p.mean(0)-.5)[None], p[1:]-p[0]])
    for i in range(6):
        for k in range(12):
            z = direct[:, :, i].T
            np.testing.assert_allclose(shifted[:,i,k*12:k*12+12], (z-z.mean(0))*s[i-1,k])


def test_need_another_participant():
    with pytest.raises(ValueError):
        measurements(np.zeros((1, 128, 6), int), np.zeros((1, 4, 128, 6)))
