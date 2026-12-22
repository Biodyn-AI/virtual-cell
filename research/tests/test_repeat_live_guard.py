"""Small exact checks for the within-image warning correction."""
from itertools import product
import numpy as np
import pytest
from scripts.repeat_live_guard import METHODS, project, forecasts, local_adjustment


def exhaustive(a, order):
    """Enumerate all contiguous partitions of the tied ordinal levels."""
    levels = np.unique(order)
    best = None
    loss = np.inf
    for boundaries in product((False, True), repeat=len(levels)-1):
        block = np.r_[0, np.cumsum(boundaries)].astype(int)
        ids = block[np.searchsorted(levels, order)]
        values = np.array([a[ids == k].mean() for k in np.unique(ids)])
        if np.any(np.diff(values) < 0):
            continue
        error = np.sum((a-values[ids])**2)
        if error < loss:
            best, loss = values[ids], error
    return best


@pytest.mark.parametrize('ties', [False, True])
def test_exhaustive_projection(ties):
    rng = np.random.default_rng(42)
    for n in range(1, 8):
        for _ in range(12):
            a = rng.random(n)
            priority = rng.integers(0, 3, n) if ties else rng.permutation(n)
            q = project(a, priority)
            np.testing.assert_allclose(q, exhaustive(a, priority), atol=1.e-14, rtol=0.)
            assert abs(a.sum()-q.sum()) < 1.e-14
            assert abs(a@a-q@q-(a-q)@(a-q)) < 1.e-14


def test_pool_only_order_conflicts_and_ties():
    a = np.array([.8, .2, .5, .9, .1])
    score = np.array([.3, .4, .4, .8, .1])
    np.testing.assert_allclose(project(a, score), [.5, .5, .5, .9, .1])
    np.testing.assert_allclose(project(a, a), a)
    np.testing.assert_allclose(project(a, np.ones(5)), np.full(5, .5))


def test_local_log_odds_are_exact_and_bounded():
    p = np.array([.2, .1, 0., 1.])
    recent = np.array([.1, .2, 1., 0.])
    pilot = np.array([.1, .1, 0., 1.])
    v = local_adjustment(p, recent, pilot)
    np.testing.assert_allclose(v[:2], [.2, .2])
    assert np.min(v) >= 0. and np.max(v) <= 1.


def inputs():
    rng = np.random.default_rng(42)
    return (rng.uniform(.001, .2, (120, 6)), np.arange(120) % 4,
            np.repeat(np.arange(36, 48, 2), 20), rng.permutation(120), 17)


def test_all_arms_and_conservation():
    z, field, h, ix, e = inputs()
    p = forecasts(z, field, h, ix, e)
    assert p.shape == (120, 14) and len(set(METHODS)) == 14 and METHODS[-1] == 'guard_joint'
    a = (32*z[:, 0]+e*local_adjustment(z[:, 2], z[:, 3], z[:, 4]))/(e+32)
    b = (32*z[:, 1]+e*z[:, 5])/(e+32)
    np.testing.assert_allclose(p[:, :3], np.column_stack([a, b, (a+b)/2]))
    for k in range(4):
        for t in range(36, 48, 2):
            keep = (field == k) & (h == t)
            m = (a[keep]+b[keep])/2
            q = p[keep, -1]
            np.testing.assert_allclose(q, exhaustive(m, b[keep]))
            np.testing.assert_allclose(m.sum(), q.sum())
            assert q@q <= m@m+1.e-14


def test_isolated_clocks_order_and_identical_inputs():
    z, field, h, ix, e = inputs()
    p = forecasts(z, field, h, ix, e)
    np.testing.assert_allclose(forecasts(z[ix], field[ix], h[ix], ix[ix], e), p[ix], atol=1.e-14)
    z[-20:] = .99
    np.testing.assert_array_equal(forecasts(z, field, h, ix, e)[:-20], p[:-20])
    z[:] = .1
    np.testing.assert_allclose(forecasts(z, field, h, ix, 0), .1)


def test_guard_input_boundaries():
    z, f, h, ix, e = inputs()
    for bad in (-1, 1.2):
        with pytest.raises(ValueError):
            forecasts(z, f, h, ix, bad)
    with pytest.raises(ValueError):
        forecasts(z, f, h, ix*0, e)
    h[-1] = 48
    with pytest.raises(ValueError):
        forecasts(z, f, h, ix, e)
    for bad in ([np.nan], [-.3], [1.01]):
        with pytest.raises(ValueError):
            project(np.array(bad), np.array([.5]))
