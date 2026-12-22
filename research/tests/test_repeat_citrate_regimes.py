import numpy as np
import pytest

from scripts.repeat_citrate_regimes import NAMES, design, fit, predict, limits


def panel():
    rng = np.random.default_rng(547)
    donors = np.repeat(np.arange(6), [1, 2, 1, 3, 1, 2])
    mass = rng.uniform(.03, .44, len(donors))
    x = rng.dirichlet(np.ones(6), (len(donors), 6))*mass[:, None, None]
    y = rng.dirichlet(np.ones(6), len(donors))*mass[:, None]
    return donors, x, y


def test_regimes_are_a_partition_and_use_only_training_scales():
    donors, x, _ = panel()
    z = x/x.sum(2, keepdims=True)
    diff = z[:, :2, :2].mean(1)-z[:, 2:, :2].mean(1)
    scales = np.mean([abs(diff[donors==d]).mean(0) for d in np.unique(donors)], 0)
    t = .5+.5*diff/(abs(diff)+scales)
    u, v, actual = design(x, donors, x[:2], 'joint')
    np.testing.assert_allclose(scales, actual)
    np.testing.assert_allclose(v, u[:2])
    np.testing.assert_allclose(u.sum(1), 1.)
    np.testing.assert_allclose(u[:, [1, 3]].sum(1), t[:, 0])
    np.testing.assert_allclose(u[:, [2, 3]].sum(1), t[:, 1])
    rotated, intact, _ = design(x, donors, x[:2], 'rotated')
    np.testing.assert_allclose(rotated, np.roll(u, 1, axis=0))
    np.testing.assert_allclose(intact, v)
    for k,j in [('first',0),('second',1)]:
        row, _, _ = design(x, donors, x[:2], k)
        np.testing.assert_allclose(row[:, 1], t[:, j])


def test_known_exact_solution_and_penalty():
    x = np.eye(6)[None, :, :]*.3
    target = np.array([[.09, .12, .09, 0., 0., 0.]])
    anchor = np.eye(6)[0]
    for strength, expected, optimum in [(0.,target[0]/.3,0.), (.5,target[0]/.3,.35), (2.,anchor,.7)]:
        w, info = fit(x, target, np.ones(1), np.ones((1,1)), anchor, .3, strength)
        np.testing.assert_allclose(w[0], expected, atol=1e-10)
        assert info['objective']==pytest.approx(optimum, abs=1.e-10)
        assert info['gap'] < 1.e-8 and info['interior_gap'] < 1.e-8


def test_fit_matches_grid_with_tied_experts_and_multiple_samples():
    d, x, y = panel()
    w = np.array([1./(6*(d==i).sum()) for i in d])
    x[:, 2:] = x[:, :1]
    result, info = fit(x, y, w, np.ones((len(d),1)), np.ones(6)/6, 1., 0.)
    grid = np.linspace(0, 1, 2001)
    mixtures = x[:, 0, None]+grid[:, None]*(x[:, 1]-x[:, 0])[:, None]
    best = (w @ (.5*abs(mixtures-y[:, None]).sum(2))).min()
    assert info['objective'] <= best+1.e-10
    assert best-info['objective'] < 1.e-4
    np.testing.assert_allclose(result.sum(1), 1.)


def test_all_arms_mass_and_donor_weighting():
    d, x, y = panel()
    pred, checks = predict(d, x, y, x[:3])
    assert len(NAMES)==len(checks['methods'])==8 and pred.shape==(8,3,6)
    assert np.min(pred)>=0.
    np.testing.assert_allclose(pred.sum(2), np.tile(x[:3,0].sum(1),(8,1)),atol=1.e-12)
    repeat = np.r_[np.arange(len(d)), np.where(d==3)[0]]
    duplicate, _ = predict(d[repeat], x[repeat], y[repeat], x[:3])
    np.testing.assert_allclose(duplicate[-1], pred[-1], atol=1.e-9)
    for i, name in enumerate(NAMES):
        w = np.array(checks['methods'][name]['weights'])
        np.testing.assert_allclose(pred[i], np.einsum('be,bek->bk', w, x[:3]), atol=1.e-12)


def test_hindsight_bounds_separate_tumors_within_person():
    x = np.tile(.3*np.eye(6), (3,1,1))
    y = .3*np.eye(6)[:3]
    rows = limits(np.array([1,1,2]), x, y)
    np.testing.assert_allclose(rows['tumor'], 0., atol=1.e-12)
    np.testing.assert_allclose(rows['donor'], [.15,0.], atol=1.e-12)
    x[:] = .05
    rows = limits(np.array([1,1,2]), x, y)
    np.testing.assert_allclose(rows['donor'], .25, atol=1.e-12)


def test_invalid_profiles_are_rejected():
    d, x, y = panel()
    for value in (np.nan, -.1, 1.):
        bad = x.copy()
        bad[0, 0, 0] = value
        with pytest.raises(ValueError):
            predict(d, bad, y, x[:2])
        with pytest.raises(ValueError):
            predict(d, x, y, bad[:2])
