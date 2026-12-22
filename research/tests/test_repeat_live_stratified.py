from itertools import combinations

import numpy as np
import pytest
from scipy.special import logsumexp

from scripts.repeat_live_stratified import METHODS, conditional, calibrate, forecasts


def enumerate_subsets(score, events):
    sets = np.zeros((len(list(combinations(score, int(events.sum())))), len(score)))
    for row, indices in enumerate(combinations(range(len(score)), int(events.sum()))):
        sets[row, list(indices)] = 1.
    logits = sets @ score
    normal = logsumexp(logits)
    return normal - score @ events, np.exp(logits - normal) @ sets - events


def test_conditional_sums_and_gradient_match_all_subsets():
    rng = np.random.default_rng(520)
    sizes = [1, 3, 5, 6, 3, 4, 8, 8, 7]
    counts = [0, 1, 2, 4, 3, 2, 7, 4, 0]
    group = np.repeat(np.arange(len(sizes)), sizes)
    label = np.concatenate([np.arange(s) < m for s, m in zip(sizes, counts)])
    x = rng.normal(size=len(group)) * 30
    weight = rng.uniform(.25, 4, size=len(sizes))
    expected = 0.
    gradient = np.zeros_like(x)
    for k, w in enumerate(weight):
        use = group == k
        val, delta = enumerate_subsets(x[use], label[use])
        expected += w * val
        gradient[use] = w * delta
    loss = conditional(group, label, weight)
    shift = rng.normal(size=len(weight)) * 1000
    for v in x, x + shift[group]:
        value, slope = loss(v)
        np.testing.assert_allclose(value, expected, atol=1e-10, rtol=0.)
        np.testing.assert_allclose(slope, gradient, atol=1e-11, rtol=0.)
    direction = rng.normal(size=len(x))
    finite = (loss(x + 1e-4 * direction)[0] - loss(x - 1e-4 * direction)[0]) / 2e-4
    np.testing.assert_allclose(finite, direction @ gradient, atol=1e-8, rtol=0.)


def test_calibration_handles_boundaries_and_extreme_scores():
    g = np.array([3, 2, 1, 0, 1, 2, 1, 3])
    x = np.array([-1000., 800., 2., 4., 7., -1200., 8., 1000.])
    rate = np.array([0., .4, 1., .125])
    q, gap = calibrate(x, g, rate)
    assert gap < 1e-10
    np.testing.assert_allclose(np.bincount(g, q) / np.bincount(g), rate, atol=1e-12)
    np.testing.assert_allclose(q[[0, 1, 3, 5, 7]], [0., 1., 0., 1., .25], atol=1e-12)
    assert np.all(np.diff(q[g == 1]) > 0)


def panel():
    rng = np.random.default_rng(520)
    h = np.repeat(np.arange(24, 48, 2), 9)
    f = np.tile(np.repeat([0, 1], [4, 5]), 12)
    z = rng.uniform(.01, .36, (len(h), 6))
    b = rng.integers(2, size=len(h))
    n = len(h) // 2
    y = rng.integers(2, size=n)
    g = (h[n:] - 36) + f[n:]
    old = rng.uniform(.01, .36, (n, 2))
    return z, b, h, f, y, old, g


def test_held_totals_and_other_frames():
    z, b, h, f, y, old, g = panel()
    n = len(y)
    p, info = forecasts(z, b, h, f, y, old)
    assert p.shape == (n, 11) and METHODS[-1] == 'stratified_joint'
    assert info['maximum_gap'] < 1e-6 and np.all((0 <= p) & (p <= 1))
    for k in range(p.shape[1]):
        if METHODS[k] == 'stratified_unshifted':
            continue
        target = old[:, int(METHODS[k] == 'stratified_previous')]
        np.testing.assert_allclose(np.bincount(g, p[:, k]), np.bincount(g, target), atol=1e-11)
    idx = np.random.default_rng(521).permutation(n)
    mixed = np.r_[idx, idx + n]
    perm, _ = forecasts(z[mixed], b[mixed], h[mixed], f[mixed], y[idx], old[idx])
    np.testing.assert_allclose(perm, p[idx], atol=1e-7)
    z[n + 4:] *= .05
    old[4:] *= .05
    other, _ = forecasts(z, b, h, f, y, old)
    np.testing.assert_allclose(other[:4], p[:4], atol=1e-12, rtol=0.)


def test_no_events_and_bad_labels():
    z, b, h, f, y, old, _ = panel()
    for constant in [0, 1]:
        p, _ = forecasts(z, b, h, f, np.full_like(y, constant), old)
        np.testing.assert_allclose(p[:, -1], p[:, 0], atol=1e-12)
    for bad in y[:-1], np.r_[y, 1], y * 2:
        with pytest.raises(ValueError):
            forecasts(z, b, h, f, bad, old)
    h[-1] = 48
    with pytest.raises(ValueError):
        forecasts(z, b, h, f, y, old)
