import numpy as np
import pytest
from scipy.optimize import minimize

from scripts import repeat_five_gating as g
from scripts.repeat_five_matched import visible


def test_literal_cell_memberships_and_identical_forecasts():
    p = np.zeros((2, 4, 64))
    p[0, 1] = .5
    p[1, 2:] = .75
    d = g.distances(p)
    np.testing.assert_allclose(d, [[.25, 0, .0625], [0, 0, .5625]])
    u, v = g.coordinates(d, d.mean(0).clip(min=1e-6)).T
    np.testing.assert_allclose(u, [2.1/2.2, .5])
    np.testing.assert_allclose(v, [1/6, 1.8/2.8])
    a = g.memberships(np.stack([u, v], -1), 'joint')
    np.testing.assert_allclose(a.sum(1), 1)
    np.testing.assert_allclose(a[:, 1]+a[:, 3], u)
    np.testing.assert_allclose(a[:, 2]+a[:, 3], v)


def test_quadratic_matches_literal_mixture_and_constrained_minimum():
    rng = np.random.default_rng(116)
    p = np.sort(rng.uniform(size=(25, 4, 64)), axis=-1)
    y = rng.integers(30, size=len(p))
    basis = rng.dirichlet(np.ones(4), size=len(p))
    center = rng.dirichlet(np.ones(4))
    weights, gap = g.solve(p, y, basis, center, .5)
    assert gap < 1.e-9 and weights.min() >= 0
    np.testing.assert_allclose(weights.sum(1), 1.)
    scale = np.mean(((p-p.mean(1, keepdims=True))**2)@g.WIDTH)
    truth = y[:, None] <= g.GRID[:-1]

    def error(w):
        mixture = (basis@w.reshape(4, 4))[:, :, None]*p
        return (((mixture.sum(1)-truth)**2)@g.WIDTH).mean() + .5*scale*((w.reshape(4,4)-center)**2).sum()/4

    alt = minimize(error, np.full(16, .25), method='SLSQP', bounds=[(0,1)]*16,
                   constraints={'type':'eq', 'fun':lambda w:w.reshape(4,4).sum(1)-1},
                   options={'ftol':1.e-13,'maxiter':500})
    assert alt.success and abs(alt.fun-error(weights)) < 1.e-10


def test_correct_expert_is_selected_separately_for_each_group():
    p = np.ones((24, 4, 64))
    p[:12, 0] = 0
    p[12:, 1] = 0
    basis = np.eye(2)[np.arange(24)//12]
    weights, gap = g.solve(p, np.full(24, g.GRID[-1]), basis, np.full(4, .25), .05)
    assert gap < 1.e-9 and np.min(np.diag(weights)) > .95


def test_gating_forecast_is_bounded_and_rotation_stays_inside_person():
    rng = np.random.default_rng(541)
    p = np.sort(rng.random((2, 4, 128, 6, 64)), axis=-1)
    y = rng.integers(70, size=(2, 128, 6))
    fit, gap = g.fit(p, y)
    assert gap < 1.e-9
    q = p[1, :, :27]
    scores = g.issue(q, fit)
    assert scores.shape == (10,27,6,64) and len(set(g.METHODS)) == 10
    assert np.diff(scores, axis=-1).min() >= -1.e-13 and scores.min() >= 0 and scores.max() <= 1
    np.testing.assert_array_equal(scores[:2], q[2:])
    np.testing.assert_allclose(scores[2], q[2:].mean(0))
    np.testing.assert_allclose(scores[3], q.mean(0))
    for j in [0, 17]:
        for k in (0, 5):
            d = g.distances(q[:, j-1, k])
            a = g.memberships(g.coordinates(d,fit['scale'][k]), 'joint')
            np.testing.assert_allclose(scores[6,j,k], (a@fit['rotated'][k])@q[:,j,k])
    assert np.max(abs(g.issue(q[:, ::-1], fit)[-1, ::-1]-scores[-1])) < 1.e-13
    with pytest.raises(ValueError):
        g.fit(p[:,:,:127],y[:,:127])
    with pytest.raises(ValueError):
        g.fit(p, y.astype(float)*np.nan)


def test_constant_experts_have_no_artificial_preferences():
    p = np.full((2,4,128,6,64),.25)
    y = np.zeros((2,128,6), dtype=int)
    fit, gap = g.fit(p,y)
    assert gap < 1.e-12
    for name,value in fit.items():
        if name != 'scale':
            np.testing.assert_allclose(value,.25)
    np.testing.assert_allclose(g.issue(p[0], fit), .25)


def test_visible_inputs_keep_reference_features_and_never_use_query_counts():
    rng = np.random.default_rng(74)
    x = rng.integers(12, size=(128,5))
    q = rng.integers(9, size=(21,5))
    y = rng.integers(7, size=(128,6))
    train,test = g.local_inputs(x,q,y)
    assert train.shape == (128,42) and test.shape == (21,42)
    np.testing.assert_allclose(train[:,:30],visible(x,q),atol=1.e-13)
    np.testing.assert_allclose(test[:,-12:], np.broadcast_to(np.r_[np.log1p(y).mean(0),np.log1p(y).std(0)],(21,12)))
    # Reordering the visible queries changes the order of the floating-point
    # sums in study 517. Repeating the original order must still be exact.
    np.testing.assert_allclose(test[::-1],g.local_inputs(x,q[::-1],y)[1],rtol=0.,atol=1.e-14)
    np.testing.assert_array_equal(test,g.local_inputs(x,q,y)[1])
    with pytest.raises(ValueError):
        g.local_inputs(x,q,y[:127])
