import numpy as np
import pytest
from scripts.repeat_five_limits import optimum, costs, compare, omit
from scripts.repeat_five_integrated import mixtures


def diagonal(a, b):
    return np.array([np.diag([a, b])], dtype=float)


def test_one_lab_interior_and_repeated_forecasts():
    first = diagonal(1, 4)
    for matrix in (first, first[:, [0, 0, 1]][:, :, [0, 0, 1]]):
        w, low, high, alpha = optimum(matrix)
        assert low - 1e-12 <= .8 <= high + 1e-12
        assert high - low < 1e-8 and w.min() >= 0
        np.testing.assert_allclose(w.sum(1), 1.)
        assert abs(w[0, -1] - .2) < 1e-8


def test_separate_markers_can_improve_on_shared_weights():
    matrices = np.vstack([diagonal(1, 4), diagonal(4, 1)])
    common, low, high, _ = optimum(matrices)
    assert low - 1e-12 <= 1.25 <= high + 1e-12
    np.testing.assert_allclose(common, [[.5, .5], [.5, .5]])
    separate, low, high, _ = optimum(matrices, by_marker=True)
    assert low - 1e-12 <= .8 <= high + 1e-12
    np.testing.assert_allclose(separate, [[.8, .2], [.2, .8]])


def test_opposing_optima_and_binding_single_site():
    left, right = diagonal(1, 4), diagonal(4, 1)
    w, lower, upper, alpha = optimum(left, right)
    assert abs(alpha - .5) < 1e-7
    assert lower <= 1.25 + 1e-12 and upper >= 1.25 - 1e-12
    boundary = np.array([[[1., 1.5], [1.5, 3.]]])
    for a, b in ((boundary, boundary/3), (boundary/3, boundary)):
        w, lower, upper, _ = optimum(a, b)
        assert lower <= 1 + 1e-12 and upper >= 1 - 1e-12
        np.testing.assert_allclose(w, [[1., 0.]], atol=1e-9)


def test_certificates_against_grid_and_feasible_weights():
    rng = np.random.default_rng(528)
    grid = np.column_stack((np.linspace(0, 1, 201), np.linspace(1, 0, 201)))
    for _ in range(6):
        x = rng.normal(size=(2, 2, 4, 2))
        a, b = x.transpose(0, 1, 3, 2) @ x
        losses = [np.einsum('pi,mij,pj->mp', grid, matrix, grid) for matrix in (a, b)]
        for separate in [True, False]:
            w, low, high, _ = optimum(a, b, by_marker=separate)
            if separate:
                grid_loss = np.maximum(*[(u[0, :, None]+u[1, None, :])/2 for u in losses]).min()
            else:
                grid_loss = np.maximum(*[u.mean(0) for u in losses]).min()
            assert low <= grid_loss + 1e-12 and high - low < 1e-8
            assert abs(max(costs(m, w) for m in (a, b)) - high) < 1e-10
            if not separate:
                np.testing.assert_array_equal(w[0], w[1])


def test_held_comparisons_and_every_omission_against_literal_predictions():
    rng = np.random.default_rng(4)
    error = rng.normal(size=(7, 3, 11, 6))
    matrices = error.transpose(0, 1, 3, 2) @ error / 11
    idx = [0, 2, 5]
    weights = rng.dirichlet(np.ones(3), size=(4, 3))
    expanded = np.concatenate((error, np.einsum('nmji,hmi->nmjh', error[..., idx], weights)), axis=-1)
    values = expanded.transpose(0, 1, 3, 2) @ expanded / 11
    for held in [None, *range(7)]:
        ids = [i for i in range(7) if i != held]
        matrix = omit(matrices.sum(0), len(matrices), None if held is None else matrices[held])
        direct, rival, own, rank = compare(matrix, idx, weights)
        np.testing.assert_allclose(direct, matrices[ids].mean(0)[:, idx][:, :, idx])
        full = values[ids].mean((0, 1))
        field = mixtures(full, list(range(9)))
        assert abs(rival - field.min()) < 1e-12 and abs(own - full[-1, -1]) < 1e-12
        assert rank == 1 + int((field < own - 1e-12).sum())


def test_indefinite_or_misaligned_costs_are_rejected():
    with pytest.raises(ValueError):
        optimum(diagonal(-1, 1))
    with pytest.raises(ValueError):
        optimum(diagonal(1, 1), np.eye(3)[None])
    with pytest.raises(ValueError):
        optimum(np.ones((3, 2, 2))*np.nan)
