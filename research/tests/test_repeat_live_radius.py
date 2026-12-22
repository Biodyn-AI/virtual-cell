import numpy as np
import pytest
from scipy.optimize import brentq
from scripts.repeat_live_radius import METHODS, forecasts, midranks, preserve_spread


def test_project_against_constrained_optimizer():
    rng = np.random.default_rng(521)
    lower = upper = 0
    for _ in range(25):
        b = rng.beta(.4, .45, 10)
        score = rng.normal(size=len(b))
        g = np.zeros(len(b), int)
        q, gap, fallback = preserve_spread(b, score, g)
        assert not fallback and gap < 1e-10
        lower += (q == 0).sum()
        upper += (q == 1).sum()
        np.testing.assert_allclose([q.sum(), q @ q], [b.sum(), b @ b], atol=1e-11, rtol=0.)
        # Independently solve the sum and norm equations with nested roots.
        def shifted(scale):
            raw = score * scale
            offset = brentq(lambda a: np.clip(raw + a, 0., 1.).sum() - b.sum(),
                            -raw.max(), 1. - raw.min(), xtol=1.e-14)
            return np.clip(raw + offset, 0., 1.)

        def remaining(scale):
            x = shifted(scale)
            return x @ x - b @ b

        peak = 1.
        while remaining(peak) < 0:
            peak *= 2.
            assert peak < 1.e5
        other = shifted(brentq(remaining, 0., peak, xtol=1.e-13))
        np.testing.assert_allclose(other, q, rtol=0., atol=1e-10)
    assert min(lower, upper) > 0


def test_degenerate_images_and_tied_scores():
    b = np.array([0., .1, 1., .4, .1, 0., .6, .9, .8])
    g = np.array([1, 0, 1, 2, 0, 1, 3, 3, 3])
    x = np.array([1., 5., -4., 1., 7., .5, 2., 2., 2.])
    q, gap, fallback = preserve_spread(b, x, g)
    np.testing.assert_allclose(q, [1., .1, 0., .4, .1, 0., .6, .9, .8], atol=1e-12)
    assert gap < 1e-10 and fallback == 1
    ranks = midranks(x[:, None], g)[:, 0]
    np.testing.assert_allclose(ranks, [2/3, -.5, -2/3, 0, .5, 0, 0, 0, 0], atol=1e-12)


def panel():
    rng = np.random.default_rng(520)
    hour = np.repeat(np.arange(24, 48, 2), 15)
    field = np.tile(np.repeat([0, 1, 2], [4, 5, 6]), 12)
    z = rng.uniform(.01, .36, (len(hour), 6))
    x = rng.normal(size=(len(hour), 30))
    x[:, 0] = hour
    x[:, 2] = rng.integers(2, size=len(x))
    n = len(hour) // 2
    ix = np.arange(len(hour))
    return z, x, field, ix, rng.integers(2, size=n), rng.uniform(.01, .4, n)


def test_invariants_and_distribution_held():
    z, x, f, ix, y, b = panel()
    n = len(y)
    p, info = forecasts(z, x, f, ix, y, b)
    assert p.shape == (n, 11) and METHODS[-1] == 'radius_joint'
    assert np.all((0 <= p) & (p <= 1)) and info['projection'] < 1e-10
    for group in range(3):
        for h in range(36, 48, 2):
            use = (x[n:, 0] == h) & (f[n:] == group)
            np.testing.assert_allclose(p[use].sum(0), b[use].sum(), atol=1e-10, rtol=0.)
            q = np.delete(p[use], METHODS.index('radius_mean'), axis=1)
            np.testing.assert_allclose((q**2).sum(0), (b[use]**2).sum(), atol=1e-10, rtol=0.)
            np.testing.assert_array_equal(np.sort(p[use, METHODS.index('radius_sort')]), np.sort(b[use]))
    order = np.random.default_rng(522).permutation(n)
    idx = np.r_[order, n+order]
    x[:, 13:] = 7 * x[:, 13:] - 4
    other, _ = forecasts(z[idx], x[idx], f[idx], ix[idx], y[order], b[order])
    np.testing.assert_allclose(other, p[order], atol=1e-9, rtol=0.)
    x[n+4:, 13:] *= -1
    b[4:] *= .1
    z[n+4:] *= .02
    changed, _ = forecasts(z, x, f, ix, y, b)
    np.testing.assert_allclose(changed[:4], p[:4], atol=1e-10, rtol=0.)


def test_reject_bad_inputs():
    z, x, f, ix, y, b = panel()
    for bad_y in y[:-1], np.r_[y, 1], 3*y:
        with pytest.raises(ValueError):
            forecasts(z, x, f, ix, bad_y, b)
    x[-1, 0] = 48
    with pytest.raises(ValueError):
        forecasts(z, x, f, ix, y, b)
