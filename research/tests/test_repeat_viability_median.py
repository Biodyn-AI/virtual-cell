"""Small independent calculations for the pooled and position-specific medians."""
import numpy as np
import pytest

from scripts.repeat_viability_median import predict, project


def test_reporting_rule_is_per_grid_and_exact():
    x = np.full((4, 2, 3), 91.)
    x[:, 1, 0] = [100., 100.00001, 99.99999, 115.]
    values = np.full((4, 3, 3), 109.)
    values[:, 0, 0] = -1.
    bounded = project(x, values)
    np.testing.assert_array_equal(bounded[:, 2, 1], [100., 109., 109., 109.])
    np.testing.assert_array_equal(bounded[:, 0, 0], np.zeros(4))
    assert values.max() == 109. and values.min() == -1.
    with pytest.raises(ValueError):
        project(x, values[:2])


def test_pair_mass_and_lower_tie():
    x = np.full((4, 2, 3), 80.)
    y = np.broadcast_to(np.array([62., 89., 89., 89.])[:, None, None], (4, 3, 3))
    # Three repeated grids in one pair carry the same total weight as the first grid.
    np.testing.assert_allclose(predict(x, y, ['a', 'b', 'b', 'b'], x[:1]), 62.)
    np.testing.assert_allclose(predict(x, y, ['a', 'b', 'c', 'd'], x[:1]), 89.)


@pytest.mark.parametrize('mode', ['pooled', 'position', 'raw', 'plain', 'uncorrected'])
def test_against_weighted_sort_and_axis_reversal(mode):
    rng = np.random.default_rng(310)
    x = rng.uniform(45., 119., (5, 2, 3))
    y = rng.uniform(25., 115., (5, 3, 3))
    pairs = ['a', 'b', 'a', 'b', 'c']
    query = rng.uniform(37., 127., (3, 2, 3))

    def coordinate(grid, i, j):
        # Enumerate all contiguous partitions independently of the production projection.
        def fit(t):
            a, b, c = t
            options = [t, [(a+b)/2, (a+b)/2, c], [a, (b+c)/2, (b+c)/2], [t.mean()]*3]
            valid = [o for o in options if o[0] >= o[1] >= o[2]]
            return np.clip(min(valid, key=lambda o: np.sum((t-o)**2)), 0., 100.)
        levels = np.array([fit(grid[0])[i], fit(grid[1])[j]])
        raw = np.array([grid[0, i], grid[1, j]])
        start = levels.prod()/100.
        if mode != 'plain':
            start += (raw.prod() - raw.clip(0., 100.).prod())/150.
        return start, np.sort(raw if mode == 'raw' else levels)

    expected = np.empty((len(query), 3, 3))
    for k, i, j in np.ndindex(expected.shape):
        start, z = coordinate(query[k], i, j)
        entries = []
        for n, u, v in np.ndindex(y.shape):
            if mode == 'position' and sorted((u, v)) != sorted((i, j)):
                continue
            base, feature = coordinate(x[n], u, v)
            weight = np.exp(-np.sum((feature-z)**2)/128.) / pairs.count(pairs[n])
            entries.append((y[n, u, v]-base, weight))
        residual, mass = np.array(sorted(entries)).T
        delta = residual[np.searchsorted(np.cumsum(mass), mass.sum()/2.)]
        expected[k, i, j] = start if mode == 'uncorrected' else start + delta

    actual = predict(x, y, pairs, query, mode)
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0.)
    flipped = predict(x[::-1, ::-1], y[::-1].transpose(0, 2, 1), pairs[::-1], query[::-1, ::-1], mode)
    np.testing.assert_allclose(actual, flipped[::-1].transpose(0, 2, 1), atol=1e-10, rtol=0.)


def test_refuse_incomplete_inputs():
    x, y = np.ones((3, 2, 3)), np.ones((3, 3, 3))
    for args in [(x, y, ['a'], x), (x, y, ['a']*3, x, 'other'), (x, y*np.nan, ['a']*3, x)]:
        with pytest.raises(ValueError):
            predict(*args)
