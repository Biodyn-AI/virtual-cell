"""Small independent checks for reference-only distribution adjustments."""
import numpy as np
from scipy.optimize import minimize
from scripts.repeat_panel_odds import (
    derivatives, solve, adjust, standardize, expand, weights, train, apply, METHODS, WIDTHS, GRID,
)


def test_log_odds_and_endpoints():
    p = np.linspace(0, 1, 21)[None, :]
    steps = derivatives(p)
    for k in range(2):
        direction = np.eye(2)[[k]] * 1e-5
        diff = (adjust(p, direction) - adjust(p, -direction)) / 2e-5
        np.testing.assert_allclose(diff, steps[..., k], atol=2e-10)
    fitted = adjust(p, np.array([[8., -3.]]))
    assert np.all(np.diff(fitted) >= 0)
    assert fitted[0, 0] == 0 and fitted[0, -1] == 1
    assert fitted[0, 10] == 1/(1+np.exp(-1.5))


def test_joint_fit_matches_literal_weighted_regression():
    rng = np.random.default_rng(815)
    x = np.column_stack([np.ones(35), rng.normal(size=(35, 3))])
    p = np.sort(rng.random((35, len(WIDTHS))), axis=1)
    target = (rng.integers(10, size=(35, 1)) <= GRID[:-1]) - p
    j = derivatives(p)
    design = (x[:, None, None, :]*j[..., None]).reshape(-1, 8)
    penalty = np.mean(np.sum(WIDTHS[None, :, None] * j**2, axis=1), axis=0)
    ridge = np.outer(penalty*77, [.1, 1, 1, 1]).ravel()
    inv = np.vstack([np.sqrt(np.tile(WIDTHS, len(x)))[:, None]*design, np.diag(np.sqrt(ridge))])
    rhs = np.r_[np.sqrt(np.tile(WIDTHS, len(x)))*target.ravel(), np.zeros(8)]
    expected = np.linalg.lstsq(inv, rhs, rcond=None)[0].reshape(2, 4)
    for shift_only in [False, True]:
        got = solve(x, j, target, 77, shift_only=shift_only)
        if shift_only:
            expected[0] = np.linalg.lstsq(inv[:, :4], rhs, rcond=None)[0]
            expected[1] = 0.
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)


def test_probability_mixture_matches_independent_solution():
    rng = np.random.default_rng(51)
    x = rng.normal(size=(200, 6))
    y = x @ np.array([-.7, .45, .6, .7, .01, -.2])
    gram = x.T @ x / len(x)
    direction = x.T @ y / len(x)
    v = weights(gram, direction, .25)
    def cost(b):
        return np.mean((x@b-y)**2) + .25*(np.diag(gram) @ (b*b))
    oracle = minimize(cost, np.zeros(6), bounds=[(0, 1)]*6, method='SLSQP',
                      constraints={'type': 'ineq', 'fun': lambda u: 1-u.sum()}, tol=1e-13)
    assert oracle.success and v.sum() <= 1+1e-12 and v.min() >= 0
    assert abs(cost(v)-oracle.fun) < 1e-11
    np.testing.assert_array_equal(weights(gram, -np.ones(6), 1.), np.zeros(6))


def test_held_people_and_query_row_exchange():
    rng = np.random.default_rng(23)
    x = rng.normal(size=(4*128, 74))
    x[:, 2] = 1.
    xref = x[128:]
    transform = standardize(xref)
    assert np.all(expand(x[:5], transform)[:, 3] == 0)
    p = np.sort(rng.uniform(size=(len(x), 7, len(WIDTHS))), axis=-1)
    y = rng.integers(25, size=(len(x), 7))
    bank = train(x, p, y)
    assert all(held.isdisjoint(used) for held, used in bank['folds'])
    assert sorted(i for held, used in bank['folds'] for i in held) == list(range(4))
    original = apply(bank, x[:11], p[:11])
    reverse = apply(bank, x[10::-1], p[10::-1])
    assert tuple(original) == METHODS
    for name, value in original.items():
        np.testing.assert_allclose(value, reverse[name][::-1], atol=1e-13, rtol=0)
        assert np.diff(value, axis=-1).min() >= -1e-14 and value.min() >= 0 and value.max() <= 1
