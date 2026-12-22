import numpy as np
import pytest
from scipy.optimize import minimize

from scripts import repeat_five_local_weights as model


def curves(n, cells):
    rng = np.random.default_rng(cells)
    return rng.dirichlet(np.ones(65), size=(n, 10, cells, 6)).cumsum(-1)[..., :64]


def test_cross_products_use_within_person_block_centering():
    x = curves(2, 96)
    y = np.random.default_rng(38).integers(50, size=(2, 96, 6))
    plain, centered = model.products(x, y)
    for i, marker in ((0, 3), (1, 0), (1, 5)):
        for j, k in ((4, 8), (9, 9), (0, 1)):
            total, adjusted = [], []
            for block in np.split(np.arange(96), 3):
                truth = y[i, block, marker, None] <= model.GRID[:-1]
                a = x[i, j, block, marker] - truth
                b = x[i, k, block, marker] - truth
                total.append(((a*b) @ model.WIDTH).mean())
                adjusted.append((((a-a.mean(0))*(b-b.mean(0))) @ model.WIDTH).mean())
            assert plain[i, marker, j, k] == pytest.approx(np.mean(total), abs=1.e-13)
            assert centered[i, marker, j, k] == pytest.approx(np.mean(adjusted), abs=1.e-13)


@pytest.mark.parametrize('scale', [0., 1., 4.])
def test_penalty_matches_literal_scalar_objective(scale):
    rng = np.random.default_rng(82)
    x = rng.normal(size=(11, 6, 4))
    gram = x.transpose(0, 2, 1) @ x
    anchor = np.array([.01, .09, .4, .5])
    w, gap = model.solve(gram, anchor, scale)
    assert gap < 1.e-9
    d = gram.mean(0).diagonal().mean() - gram.mean()
    def cost(v):
        loss = np.mean([np.linalg.norm(row @ v)**2 for row in x])
        penalty = .05*d*np.sum((v-anchor)**2)
        gradient = np.array([2*(v-anchor) @ g @ anchor for g in gram])
        return loss + penalty + scale*np.var(gradient, ddof=1)/(len(x)*d)
    fit = minimize(cost, anchor, method='SLSQP', bounds=[(0, 1)]*4,
                   constraints={'type':'eq', 'fun':lambda v: v.sum()-1},
                   options={'ftol':1.e-13})
    assert fit.success
    np.testing.assert_allclose(w, fit.x, rtol=0., atol=1.e-6)
    assert abs(cost(w)-cost(fit.x)) < 1.e-10


def test_identical_inputs_keep_center_including_zero_residual():
    anchor = np.arange(1., 6.)/15
    for level in (0., .3):
        w, gap = model.solve(np.full((4, 5, 5), level), anchor, 1.)
        np.testing.assert_allclose(w, anchor, atol=1.e-8, rtol=0.)
        assert gap < 1.e-9


def test_weights_controls_and_permutations():
    x, q = curves(3, 96), curves(3, 32)
    y = np.random.default_rng(67).integers(50, size=(3, 96, 6))
    out, weights, gap = model.forecasts(x, q, y)
    assert gap < 1.e-9 and model.valid(out)
    assert weights.shape == (8, 6, 10) and weights.min() >= 0
    np.testing.assert_allclose(weights.sum(2), 1., atol=1.e-12)
    np.testing.assert_array_equal(weights[0], np.repeat(weights[0, :1], 6, axis=0))
    np.testing.assert_array_equal(weights[3], np.roll(weights[-1], 1, axis=0))
    np.testing.assert_array_equal(weights[5, :, 4:], 0.)
    for k in range(8):
        for j in range(6):
            expected = sum(weights[k, j, l]*q[:, l, :, j] for l in range(10))
            np.testing.assert_allclose(expected, out[:, k, :, j], atol=1.e-13, rtol=0.)
    reverse, same, _ = model.forecasts(x[::-1], q[::-1], y[::-1])
    np.testing.assert_allclose(out, reverse[::-1], atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(weights, same, atol=1.e-10, rtol=0.)
    with pytest.raises(ValueError):
        model.forecasts(x, q[:, :9], y)
    with pytest.raises(ValueError):
        model.forecasts(x[:1], q[:1], y[:1])
    with pytest.raises(ValueError):
        model.forecasts(x, q, np.full(y.shape, np.nan))
