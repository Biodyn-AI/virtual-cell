import numpy as np
import pytest
from scipy.spatial.distance import cdist

from scripts.repeat_percentile_selection import select


def test_minimizes_distance_among_every_one_cell_exchange():
    rng = np.random.default_rng(42)
    x = rng.poisson(5, (128, 6))
    query = rng.poisson(4, (83, 6))
    bank = select(x, query)
    assert list(bank) == ['depth', 'coverage', 'greedy', 'pool', 'matched']
    for group in bank.values():
        assert group.shape == (16,) and np.all(np.diff(group) > 0) and group[0] >= 0 and group[-1] < 128
    z = np.log1p(np.vstack([x, query]))/np.log1p(query).std(0).clip(.15)
    dist = cdist(z, z, metric='sqeuclidean')
    kernel = sum(np.exp(-dist/d) for d in (3, 12, 48))/3
    for name in ('pool', 'matched'):
        block = bank[name]
        goal = np.r_[np.full(128, 1/128), np.zeros(len(query))] if name == 'pool' else (
            np.r_[np.zeros(128), np.full(len(query), 1/len(query))])

        def score(ids):
            residual = np.bincount(ids, minlength=len(goal))/16 - goal
            return residual @ kernel @ residual

        best = score(block)
        for i in range(16):
            for j in np.setdiff1d(np.arange(128), block):
                other = block.copy()
                other[i] = j
                assert best <= score(other) + 1e-12
        if name == 'matched':
            assert best <= score(bank['greedy']) + 1e-12


def test_constant_counts_resolve_in_candidate_order():
    bank = select(np.zeros((128, 6), int), np.ones((70, 6), int))
    for k in ('coverage', 'greedy', 'pool', 'matched'):
        np.testing.assert_array_equal(bank[k], np.arange(16))
    np.testing.assert_array_equal(bank['depth'], np.arange(4, 128, 8))


def test_query_order_and_channel_order_do_not_choose_different_cells():
    rng = np.random.default_rng(91)
    x, query = rng.poisson(4, (2, 128, 6))
    original = select(x, query)
    alternate = select(x[:, ::-1], query[::-1, ::-1])
    for key in original:
        np.testing.assert_array_equal(original[key], alternate[key])
    with pytest.raises(ValueError):
        select(x[:-1], query)
    with pytest.raises(ValueError):
        select(x, -query)
