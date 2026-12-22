"""Small checks of split matching, training-only warning strength and its forecast."""
import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scripts.repeat_live_prototype import (
    METHODS, coordinates, neighbors, calibrate, local, forecasts,
)


def exhaustive(train, query, donor, receiver, ix, k):
    chosen = np.full((len(query), k), -1)
    dist = np.full((len(query), k), np.inf)
    for i, row in enumerate(query):
        distances = ((train-row)**2).sum(1)
        available = np.flatnonzero(donor != receiver[i])
        take = sorted(available, key=lambda a: (distances[a], ix[a]))[:k]
        chosen[i, :len(take)] = take
        dist[i, :len(take)] = distances[take]
    return chosen, dist


@pytest.mark.parametrize('k', [2, 8, 32])
def test_exact_neighbors_with_ties_and_repeated_donors(k):
    rng = np.random.default_rng(42)
    a = rng.integers(3, size=(240, 2)).astype(float)
    q = np.r_[a, rng.normal(size=(20, 2))]
    f = np.r_[np.zeros(218), np.ones(22)]
    g = np.r_[f, np.arange(20)]
    ix = rng.permutation(len(a))
    na, nd = exhaustive(a, q, f, g, ix, k)
    fast, d2 = neighbors(a, q, f, g, ix, k)
    np.testing.assert_array_equal(fast, na)
    np.testing.assert_allclose(d2, nd, rtol=1.e-14)
    assert not np.isfinite(d2[fast < 0]).any()


def test_no_sample_has_no_update_and_uniform_is_a_mean():
    train = np.array([[0.], [1.], [2.]])
    donor = np.array([3, 3, 3])
    ix = np.arange(3)
    y = np.array([1., 0., 0.])
    q = np.array([[1.], [.1]])
    args = (train, q, donor, np.array([3, 4]), ix, y, np.array([.11, .13]), 8)
    means, effective = local(*args, uniform=True)
    np.testing.assert_allclose(means, [.11, 1./3])
    np.testing.assert_allclose(effective, [0., 3.])
    weighted, n = local(*args)
    assert weighted[0] == .11 and weighted[1] > .96 and 1 < n[1] < 2


def test_strictly_out_of_recording():
    rng = np.random.default_rng(99)
    data = rng.normal(size=(90, 3))
    ix = rng.permutation(90)
    f = ix % 3
    y = rng.integers(2, size=90)
    args = (data, data[f==1], f, f[f==1], ix)
    first, _ = local(*args, y, np.full(30, .1), 8)
    y[f==1] = 1-y[f==1]
    second, _ = local(*args, y, np.full(30, .1), 8)
    np.testing.assert_array_equal(first, second)


def test_weighted_fit_minimizes_training_brier_including_boundaries():
    f = np.array([1, 2, 2, 2, 2, 3])
    b = np.full(6, .05)
    g = np.array([.8, .7, .4, 0., .9, .8])
    for y in (np.zeros(6), np.ones(6), np.array([0, 0, 0, 0, 0, 1])):
        opt = calibrate(b, g, y, f)
        def risk(t):
            error = (b+t*g-y)**2
            return np.mean([error[f==i].mean() for i in np.unique(f)])
        other = minimize_scalar(risk, bounds=(0, 1), method='bounded')
        assert risk(opt) <= other.fun + 1.e-13
    assert calibrate(b, g*0, np.zeros(6), f) == 0.


def test_distinguish_sustained_decline_from_latest_drop():
    x = np.zeros((3, 30))
    x[:, 17] = [-.1, -.1, .1]
    x[:, 19] = [-.25, 0., -.4]
    x[:, 21] = [-.25, -.1, -.4]
    x[:, 26] = [.15, .12, .5]
    z = np.full((3, 10), .03)
    motion = {'joint': np.array([[2., 1.]]*3), 'image': np.array([[.4, .6]]*3)}
    c = coordinates(x, z, motion)
    np.testing.assert_allclose(c[:, 2], [np.log(2), 0., 0.])
    np.testing.assert_allclose(c[:, 1], [np.log(1.5), 0., 0.])
    np.testing.assert_allclose(c[:, [0, 3, 4]], [[.5, 1., -.2]]*3)


def inputs():
    rng = np.random.default_rng(77)
    x = np.zeros((240, 30))
    x[:, 0] = np.repeat(np.arange(24, 48, 2), 20)
    x[:, 17:20] = rng.normal(size=(240, 3))*.1
    x[:, 21] = -rng.uniform(0., .3, 240)
    x[:, 26] = rng.uniform(0., .1, 240)
    z = rng.uniform(.002, .1, size=(240, 10))
    f = np.arange(240) % 4
    ix = rng.permutation(240)
    y = x[:120, 17] < -.1
    trajectory = rng.normal(size=(240, 5, 2))
    return x, z, f, ix, y, trajectory


def test_only_designate_when_gated_and_no_change_from_future():
    pack = inputs()
    x, z, f, ix, y, traj = pack
    single, info = forecasts(*pack)
    assert single.shape == (120, 1) and len(info) == 1
    full, stats = forecasts(*pack, controls=True)
    assert full.shape == (120, 14) and len(stats) == len(set(METHODS)) == 14
    np.testing.assert_array_equal(single[:, 0], full[:, -1])
    assert np.min(full) >= 0. and np.max(full) <= 1.
    early = stats['prototype_joint']['theta']
    x[-20:, 17] -= 50
    traj[-20:] *= 10
    z[-20:] = .99
    changed, later = forecasts(*pack, controls=True)
    np.testing.assert_allclose(changed[:-20], full[:-20], atol=1.e-13, rtol=0.)
    assert later['prototype_joint']['theta'] == early


def test_ineligible_hours_and_label_shapes():
    x, z, f, ix, y, trajectory = inputs()
    for labels in (y[:-1], np.r_[y, 1], y.astype(int)+2):
        with pytest.raises(ValueError):
            forecasts(x, z, f, ix, labels, trajectory)
    x[-1, 0] = 48
    with pytest.raises(ValueError):
        forecasts(x, z, f, ix, y, trajectory)
