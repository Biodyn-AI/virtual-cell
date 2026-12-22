from itertools import product
import numpy as np
import pytest
from scipy.special import expit
from scripts.repeat_live_offset import (METHODS, design, fit, forecasts, errors,
                                        samples, summarize, proceed)


def test_likelihood_matches_scalar_solution_and_empty_fit():
    for value in [False, True]:
        x = np.ones((27, 1))
        z = np.full(27, -2.)
        a, check = fit(z, x, np.full(27, value), np.ones(27))
        assert abs(27*(expit(-2+a[0])-value)+a[0]) < 1e-8
        assert check < 1e-8
    a, _ = fit(z[:0], x[:0], np.array([]), np.array([]))
    assert a.tolist() == [0.]


def example():
    rng = np.random.default_rng(529)
    v = rng.uniform(.002, .22, (60, 4))
    v[1] = [0., 1., 0., 0.]
    f = np.repeat([3, 10, 4], 20)
    early = np.arange(60) % 4 < 2
    y = rng.integers(2, size=early.sum())
    return v, f, early, y


def test_forecast_uses_only_training_rows_and_same_recording():
    v, f, early, y = example()
    p, b, delta = forecasts(v, f, early, y)
    assert p.shape == (30, len(METHODS)) and b.shape == (3, 2) and delta < 1e-8
    with pytest.raises(ValueError):
        forecasts(v, f, early, np.r_[y, y])
    changed = v.copy()
    changed[~early] = v[~early][::-1]
    _, shifted, _ = forecasts(changed, f, early, y)
    np.testing.assert_array_equal(b, shifted)
    _, x = design(v[~early])
    _, idx = np.unique(f[~early], return_inverse=True)
    fixed = np.log(p[:, 1]/(1.-p[:, 1]))
    np.testing.assert_allclose(p[:, -1], expit(fixed+(x*b[idx]).sum(1)), atol=1e-11)
    assert ((p >= 0.) & (p <= 1.)).all()


def test_mismatched_correction_averages_losses_not_probabilities():
    v, f, early, y = example()
    p, b, _ = forecasts(v, f, early, y)
    _, x = design(v[~early])
    loss = errors(p, b, x, f[~early], y)
    for i, key in enumerate(np.unique(f)):
        use = f[~early] == key
        fixed = np.log(p[use, 1]/(1-p[use, 1]))
        literal = [(expit(fixed+x[use]@row)-y[use])**2 for j,row in enumerate(b) if i != j]
        assert abs(loss[i, -1]-np.mean(literal)) < 1e-12
        np.testing.assert_allclose(loss[i, :-1], ((p[use]-y[use,None])**2).mean(0))


def test_intervals_and_omissions_reselect_rivals():
    loss = np.array([[.1,.4,.2], [.4,.09,.19], [.25,.24,.21]])
    weights, mass = samples(3)
    assert mass.sum() == 27 and np.allclose(weights.sum(1), 1.)
    stats, omissions = summarize(loss, weights, mass)
    literal = np.array([loss[list(ids)].mean(0) for ids in product(range(3), repeat=3)])
    gap = literal[:, :-1].min(1) - literal[:, -1]
    assert abs(stats['low975']-gap.min()) < 1e-14
    assert abs(stats['high975']-gap.max()) < 1e-14
    for i, (j, change) in enumerate(omissions):
        mean = np.delete(loss, i, 0).mean(0)
        assert j == np.argmin(mean[:-1])
        assert abs(change-mean[j]+mean[-1]) < 1e-14


def test_advancement_requires_both_labs_and_both_controls():
    rows = {(s,k,c):dict(gain=.1,high975=.2) for s in ('Clemson20','Granada','Clemson10')
            for k in ('all','resolved') for c in ('global','mismatched')}
    rows['Clemson10','all','global']['gain'] = -.1
    assert proceed(rows)
    rows['Granada','resolved','mismatched']['high975'] = -.01
    assert not proceed(rows)
    rows['Granada','resolved','mismatched']['high975'] = .01
    rows['Clemson20','all','global']['gain'] = 0.
    assert not proceed(rows)
