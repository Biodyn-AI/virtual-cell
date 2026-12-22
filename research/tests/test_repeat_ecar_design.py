import numpy as np
import pytest

from scripts.repeat_ecar_design import choose, criteria, composition, undominated


def test_selecting_references_matches_an_explicit_intercept_and_slope_solve():
    rng = np.random.default_rng(451)
    for n in (4, 10, 23):
        x = rng.normal(size=(n, 8))
        z = np.column_stack((np.ones(n), x[:, 0]/3, (x[:, 1]-x[:, 2])/5))
        pairs, scores = criteria(x)
        assert pairs.shape == (n*(n-1)//2, 2)
        direct = []
        for i, j in pairs:
            use = z[[i, j]]
            q = np.delete(z, [i, j], axis=0)
            inverse = np.linalg.inv(use.T @ use+np.diag([0., 4., 4.]))
            direct.append(np.sqrt(1+(q @ inverse*q).sum(1)).sum())
        np.testing.assert_allclose(scores, direct, atol=1e-12)
        np.testing.assert_array_equal(choose(x), pairs[np.argmin(direct)])


def test_ties_and_missing_wells():
    np.testing.assert_array_equal(choose(np.ones((5, 8))), [0, 1])
    for bad in [np.ones((3, 8)), np.ones((5, 9)), np.full((4, 8), np.nan)]:
        with pytest.raises(ValueError):
            choose(bad)


def test_random_pair_average_is_conditioned_on_remaining_query_identity():
    error = np.array([3., 2., 4., 4., 8., 1., 2., 4.])
    q = np.repeat(np.arange(4), 2)
    assert composition(error, q, [1, 3]) == pytest.approx((2.5+4.5)/2)


def test_block_dominance_never_removes_the_envelope():
    rng = np.random.default_rng(11)
    x = rng.uniform(size=(5, 200))
    x[:, 19] = x[:, 1]
    x[:, 25] = x[:, 2] + 1
    keep = undominated(x)
    assert len(keep) < 200
    counts = rng.multinomial(5, np.full(5, .2), size=800)
    np.testing.assert_allclose((counts @ x).min(1), (counts @ x[:, keep]).min(1))
    np.testing.assert_allclose((x.sum(0)-x).min(1), (x.sum(0)-x)[:, keep].min(1))
