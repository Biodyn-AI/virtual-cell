"""Synthetic tests for the forward-only calibration of simultaneous forecasts."""
import numpy as np
from scipy.special import expit, logit
from scripts.repeat_live_rank_curve import (
    METHODS, calibrate, coordinates, fit, forward, weights, restore_total)
from scripts.repeat_live_selection import images


def example():
    rng = np.random.default_rng(59)
    clocks = np.arange(24, 48, 2)
    hours = np.repeat(clocks, 13)
    fields = np.tile(np.repeat([6, 9], [9, 4]), 12)
    z = rng.uniform(.002, .22, (len(hours), 10))
    z[:, 0] = np.where(hours < 36, .12, .09)
    same = rng.normal(size=(len(hours), 3))
    y = (rng.random((hours < 36).sum()) < .18).astype(int)
    y[hours[:len(y)] == 24] = 0
    return z, fields, hours, same, y


def test_midrank_direction_ties_and_singleton():
    s = np.array([.6, .6, .5, .2, .4, .9, .8, .2, .42])
    field = np.repeat([2, 4, 7], [5, 3, 1])
    hour = np.full(len(s), 26)
    b, x, h, d = coordinates(s, np.full(len(s), .1), field, hour)
    np.testing.assert_allclose(x + b, logit(s))
    np.testing.assert_allclose(h, [np.log(1.25)] * 2 + [0.] * 3 + [np.log(1.5), 0., 0., 0.])
    gap = logit(.9) - logit(.8)
    np.testing.assert_allclose(d, [0.] * 5 + [gap / (1 + gap)] * 3 + [0.])


def test_weighting():
    w = weights(np.array([1, 3, 3, 3]))
    np.testing.assert_allclose(w, [2, 2/3, 2/3, 2/3])


def test_prefix_excludes_current_and_later_outcomes():
    z, f, t, terms, y = example()
    early, scored, trace = forward(z, f, t, terms, y)
    assert len(early) == (t < 36).sum() - 13 and len(scored) == (t >= 36).sum()
    assert trace[0]['events'] == 0
    for i, clock in enumerate(range(26, 36, 2)):
        flip = np.where(t[:len(y)] >= clock, 1-y, y)
        changed = forward(z, f, t, terms, flip)[0]
        np.testing.assert_array_equal(changed[:13*(i+1)], early[:13*(i+1)])
        assert trace[i]['clock'] == clock and trace[i]['fitted'] == (i+1)*13
    altered = terms.copy()
    altered[t >= 36] *= -1
    np.testing.assert_array_equal(forward(z, f, t, altered, y)[0], early)


def test_invalid_clock_or_support():
    z, f, t, terms, y = example()
    for hour in (48, 22, 38):
        wrong = t.copy()
        wrong[-4:] = hour
        with np.testing.assert_raises(ValueError):
            forward(z, f, wrong, terms, y)
    with np.testing.assert_raises(ValueError):
        forward(z, f, t, terms, np.r_[y, 1])


def test_image_isolation_and_permutation():
    z, f, t, terms, y = example()
    s, q, _ = forward(z, f, t, terms, y)
    original, info = calibrate(z, f, t, y, s, q)
    assert original.shape == (len(q), len(METHODS)) and len(METHODS) == 9
    assert METHODS[-1] == 'rank_curve_joint'
    assert all(min(v['theta'][1:3] + v['theta'][4:]) >= 0 for v in info['fits'].values())
    shuffled = np.random.default_rng(81).permutation(len(q))
    order = np.r_[np.arange(len(y)), len(y)+shuffled]
    shifted, _ = calibrate(z[order], f[order], t[order], y, s, q[shuffled])
    np.testing.assert_allclose(shifted, original[shuffled], atol=1e-11)
    q2 = q.copy()
    q2[9:] = .9
    frozen, _ = calibrate(z, f, t, y, s, q2)
    np.testing.assert_array_equal(frozen[:9], original[:9])
    for ids in images(f[len(y):], t[len(y):]):
        assert abs(original[ids, METHODS.index('rank_curve_total')].sum() - q[ids].sum()) < 1e-9
        ordered = original[ids[np.argsort(q[ids])]]
        assert (np.diff(np.delete(ordered, METHODS.index('rank_curve_peer'), axis=1), axis=0) >= -1.e-14).all()


def test_restore_including_equal_scores():
    p = restore_total(np.array([0., 0., -16.]), 1.4)
    assert p[0] == p[1] > p[2]
    assert abs(p.sum() - 1.4) < 1.e-11
    np.testing.assert_allclose(restore_total(np.array([-16.]), .3), [.3])


def test_binding_constraints_and_common_fit():
    # A strongly reversed association must not be fitted by a negative slope.
    x = np.repeat([-3., 3.], 100)
    columns = np.array([np.zeros(200), x, np.maximum(0, x), np.zeros(200)])
    y = (x < 0).astype(float)
    fit_record = fit(columns, y, np.ones(200), 'common')
    slopes = np.array(fit_record['theta']).reshape(2, 3)
    np.testing.assert_allclose(slopes, 0., atol=1.e-7)
    np.testing.assert_array_equal(slopes[0], slopes[1])


def test_one_class_carries_forward_and_invalid_pilot_rejected():
    z, f, t, terms, y = example()
    y[:] = 0
    s, q, _ = forward(z, f, t, terms, y)
    pred, info = calibrate(z, f, t, y, s, q)
    assert not info['fits']
    np.testing.assert_array_equal(pred, np.repeat(q[:, None], len(METHODS), axis=1))
    with np.testing.assert_raises(ValueError):
        coordinates(np.array([.7, .8]), np.array([.2, .3]), np.ones(2), np.ones(2))
    with np.testing.assert_raises(ValueError):
        coordinates(np.array([0., .8]), np.array([.2, .2]), np.ones(2), np.ones(2))



def test_stationarity_when_objective_reduction_is_at_machine_precision():
    # A large number of rare-event forecasts can exhaust objective precision
    # while the weighted score equations still have detectable residuals.
    rng = np.random.default_rng(586)
    n = 64000
    high = rng.exponential(1., n)
    cols = np.array([np.full(n, -3.4), rng.normal(size=n), high, rng.uniform(size=n)])
    y = (rng.uniform(size=n) < expit(-3.1 + .21 * high)).astype(float)
    ref = fit(cols, y, np.ones(n), 'no_score')
    assert ref['gradient'] < 1.e-7
