import numpy as np
import pytest
from scripts import systems_protein_ceiling as ceiling


def losses(errors):
    """Literal forecasts and all three mixtures, with repetitions kept."""
    n = errors.shape[1]
    bank = [errors[:, k] for k in range(n)]
    for p in (0.5, 0.25, 0.75):
        for i in range(n):
            for j in range(i + 1, n):
                bank.append(p * errors[:, i] + (1 - p) * errors[:, j])
    return np.stack([(m**2).mean(-1) for m in bank], axis=1)


def test_products_match_direct_errors_and_quartiles():
    rng = np.random.default_rng(855)
    errors = rng.normal(size=(6, 9, 300)) / 5
    bank = losses(errors)
    gram, gap = ceiling.products(bank, 9)
    np.testing.assert_allclose(gram, (errors @ errors.transpose(0, 2, 1)) / 300,
                               rtol=0, atol=8e-17)
    assert gap < 8e-17
    bank[0, -1] += 1e-5
    with pytest.raises(ValueError):
        ceiling.products(bank, 9)
    with pytest.raises(ValueError):
        ceiling.products(bank[:, :-1], 9)


def check_optimum(grams, separate, expected):
    w, dual, lower, upper = ceiling.optimum(grams, separate)
    assert lower <= expected + 1e-12 and upper >= expected - 1e-12
    assert upper - lower < 1e-7
    assert min(w.min(), dual.min()) >= 0
    np.testing.assert_allclose(w.sum(1), 1)
    np.testing.assert_allclose(dual.sum(), 1)
    if not separate:
        np.testing.assert_allclose(w, np.tile(w[0], (len(w), 1)))
    achieved = [np.mean([w[k] @ m @ w[k] for k, m in enumerate(site)]) for site in grams]
    assert max(achieved) == pytest.approx(upper, abs=1e-12)
    return w, dual


def test_marker_identity_allows_opposite_vertex_choices():
    grams = np.array([[np.diag([0., 4.]), np.diag([4., 0.])]])
    check_optimum(grams, False, 1.)
    check_optimum(grams, True, 0.)


def test_asymmetric_dual_pair_and_unused_site():
    grams = np.array([[np.diag([4., 0.])], [np.diag([0., 1.])],
                      [np.diag([0.1, 0.1])]])
    w, dual = check_optimum(grams, True, 4 / 9)
    np.testing.assert_allclose(w[0], [1 / 3, 2 / 3], atol=1e-6)
    np.testing.assert_allclose(dual, [1 / 3, 2 / 3, 0], atol=1e-6)


def test_aliased_vertices_and_six_active_constraints():
    # Minimizing max_s (s+1)^2 * w_s^2 gives weights proportional to 1/(s+1).
    scale = np.arange(1., 7.)
    axes = np.vstack((np.eye(6), np.eye(6)[:1]))
    grams = np.stack([axes @ np.diag(row**2) @ axes.T for row in np.diag(scale)])
    w, _ = check_optimum(grams[:, None], False, 1 / sum(1 / scale)**2)
    collapsed = w[0, :6].copy()
    collapsed[0] += w[0, 6]
    np.testing.assert_allclose(collapsed, (1 / scale) / sum(1 / scale), atol=1e-6)


def test_invalid_or_infeasible_bounds_are_rejected():
    with pytest.raises(ValueError):
        ceiling.optimum(np.array([[[[1., 2.], [2., 1.]]]]), True)
    with pytest.raises(ValueError):
        ceiling.certificate(np.eye(2)[None, None], np.array([[1.1, -0.1]]),
                            np.ones(1), True, 0.)
    with pytest.raises(ValueError):
        ceiling.certificate(np.tile(np.eye(2), (1, 2, 1, 1)), np.eye(2),
                            np.ones(1), False, 0.)


def test_sweep_independent_bounds_against_exhaustive_grid():
    rng = np.random.default_rng(853)
    errors = rng.normal(size=(4, 2, 2, 20))
    grams = (errors @ errors.transpose(0, 1, 3, 2)) / 20
    weights = np.linspace(0, 1, 51)
    grid = np.stack((weights, 1 - weights), axis=1)
    markerwise = np.einsum('ti,smij,tj->smt', grid, grams, grid)
    exhaustive = np.min(((markerwise[:, 0, :, None] + markerwise[:, 1, None, :]) / 2).max(0))
    _, _, lower, upper = ceiling.optimum(grams, True)
    assert lower <= upper <= exhaustive + 1e-12


def test_multiple_weights_applied_to_person_exactly():
    rng = np.random.default_rng(870)
    errors = rng.normal(size=(6, 8, 320)) / 6
    gram, _ = ceiling.products(losses(errors), 8)
    weights = rng.dirichlet(np.ones(8), size=(4, 6))
    direct = np.einsum('tmk,mkn->tmn', weights, errors)
    np.testing.assert_allclose(ceiling.personal(gram, weights), np.mean(direct**2, axis=(1, 2)),
                               atol=1e-15, rtol=0)
