"""Confirm held-participant exclusion, centering and the small transfer fit."""
import numpy as np
from scripts import repeat_percentile_residual_forest as model


def test_within_block():
    x = np.arange(6*16).reshape(16, 6)
    u = np.linspace(0, 1, 16)[:, None] * np.ones((1, 6))
    full, average = model.features(x, u, 1-u)
    assert full.shape == (16, 25)
    np.testing.assert_allclose(full.mean(0), 0., atol=1e-14)
    np.testing.assert_allclose(average, 0.)
    np.testing.assert_allclose(full[:, 6], np.arange(16)/15-.5, atol=1e-15)


def test_leave_group_and_person_out():
    rng = np.random.default_rng(128)
    x = rng.integers(1, 5, size=(5, 128, 6))
    held = rng.random((5, 4, 128, 6))
    query = [(x[i, :50], held[i, 0, :50], held[i, 2, :50]) for i in range(len(x))]
    first = model.directions(x, held, query, trees=2)
    held[4, 3] = 0
    second = model.directions(x, held, query, trees=2)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[4][:, :, 2:], second[4][:, :, 2:])
    np.testing.assert_array_equal(first[1][:, :, :2], second[1][:, :, :2])
    assert abs(first[4]-second[4]).max() > .001
    np.testing.assert_allclose(np.asarray(first).mean(1), 0., atol=1e-14)


def test_exact_penalized_solve():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(500, 7))
    weights = model.solve(z.T @ z / len(z), [1, 4, 5], .25)
    active = z[:, [2, 5, 6]]
    rows = np.vstack([active, .5*np.diag(np.linalg.norm(active, axis=0))])
    expected = np.linalg.lstsq(rows, np.r_[-z[:, 0], np.zeros(3)], rcond=None)[0]
    np.testing.assert_allclose(weights[[1, 4, 5]], expected)
    np.testing.assert_array_equal(weights[[0, 2, 3]], 0.)
