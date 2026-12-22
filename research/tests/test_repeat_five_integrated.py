"""Direct checks of mixture loss, packed storage and within-person reassignment."""
from itertools import combinations
import numpy as np
import pytest
from scripts.repeat_five_integrated import (
    GRID, WIDTHS, product, packed, unpack, mixtures, alternatives, assignment, reference,
)


def forecasts(seed=513):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 100, 23)
    y[:4] = [0, 1, GRID[-2], GRID[-1]+1]
    cdf = rng.dirichlet(np.ones(65), size=(9, len(y))).cumsum(-1)[..., :-1]
    cdf[1] = (y[:, None] <= GRID[:-1])
    cdf[4] = cdf[3]
    return cdf, y


def test_every_mixture_matches_direct_scoring_noncontiguous():
    cdf, y = forecasts()
    gram = product(cdf, y)
    np.testing.assert_array_equal(gram, gram.T)
    np.testing.assert_array_equal(gram[1], 0.)
    np.testing.assert_allclose(gram, reference(cdf, y), rtol=1e-12, atol=1e-14)
    subset = [0, 6, 8, 1, 3, 4]
    names = [str(x) for x in range(len(cdf))]
    labels = alternatives(names, subset)
    singles = [str(x) for x in subset]
    pairs = list(combinations(subset, 2))
    assert labels == singles + [f'{t}%:{i}+{j}' for t in (25, 50, 75) for i, j in pairs]
    scores = mixtures(gram, subset)
    assert len(scores) == len(labels) == 51
    direct = list(cdf[subset]) + [w*cdf[i]+(1-w)*cdf[j] for w in (.25, .5, .75) for i,j in pairs]
    errors = direct - (y[:, None] <= GRID[:-1]).astype(float)
    expected = ((errors**2) @ WIDTHS).mean(1)
    np.testing.assert_allclose(scores, expected, rtol=1e-13, atol=1e-14)


def test_packed_rows_reconstruct_batched_and_averaged_scores():
    x, y = forecasts()
    first = product(x, y)
    second = product(x, y[::-1])
    values = np.stack([first, second])
    compressed = packed(values)
    assert compressed.shape == (2, 45)
    np.testing.assert_array_equal(unpack(compressed, 9), values)
    np.testing.assert_allclose(mixtures(values, [1, 4, 7]).mean(0),
                               mixtures(values.mean(0), [1, 4, 7]))
    with pytest.raises(ValueError):
        unpack(compressed, 10)


def test_assignment_permutation_matches_brute_force_for_all_six_markers():
    y = np.array([[0, 1, 3, 27, 2048, 1], [1, 2, 1, 5, 6, 3], [0, 2, 0, 1, 3, 0]])
    cdf = np.random.default_rng(42).dirichlet(np.ones(65), size=(3, 6)).cumsum(-1)[..., :-1]
    expected, losses = assignment(cdf, y, np.random.default_rng(17), draws=20)
    errors = cdf[:, None] - (y[None, :, :, None] <= GRID[:-1])
    oracle = ((errors**2) @ WIDTHS).mean(axis=-1)
    orders = np.random.default_rng(17).permuted(np.broadcast_to(np.arange(3), (20, 3)), axis=1)
    assert expected == pytest.approx(oracle.mean(), abs=1e-13)
    np.testing.assert_allclose(losses, oracle[np.arange(3), orders].mean(1), atol=1e-13)


def test_bad_inputs_or_rival_roster_fail_closed():
    x, y = forecasts()
    for cdf, observed in ((x[:, :-1], y), (x, y.astype(float)), (x[:, :, ::-1], y),
                          (x * np.nan, y), (x, y-1)):
        with pytest.raises(ValueError):
            product(cdf, observed)
    for indices in ([1, 1], [0, 9], [-1, 0]):
        with pytest.raises(ValueError):
            mixtures(product(x, y), indices)
    for names in (['a+b','c'], ['a','a']):
        with pytest.raises(ValueError):
            alternatives(names, [0, 1])
