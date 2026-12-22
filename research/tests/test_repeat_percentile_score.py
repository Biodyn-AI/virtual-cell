"""Synthetic midranks, paired controls, permutation tests and fractional selection."""
from itertools import combinations

import numpy as np
import pytest

from scripts import repeat_percentile_score as score


def test_percentiles_are_tie_midpoints_for_each_marker():
    y = np.array([[0, 7, 0, 1, 0, 1], [1, 7, 0, 2, 0, 5],
                  [1, 7, 1, 3, 0, 1], [4, 7, 1, 4, 1, 1]], dtype=np.uint64)
    expected = ((y[:, None] > y).sum(1) + .5*(y[:, None] == y).sum(1))/len(y)
    p = score.percentile(y)
    assert p.dtype == np.float64
    np.testing.assert_array_equal(p, expected)
    np.testing.assert_array_equal(p.mean(0), .5)


def test_every_pair_order_loss_and_vector_assignment():
    rng = np.random.default_rng(42)
    y = rng.integers(6, size=(31, 6))
    truth = score.percentile(y)
    forecasts = {k: rng.random(y.shape, dtype=np.float32) for k in ('z', 'beta', 'a', 'ours')}
    labels, matrix, shuffles = score.losses(forecasts, y, np.random.default_rng(19))
    assert labels == ['z', 'beta', 'a', 'z+beta', 'z+a', 'beta+a', '25:z+beta', '25:z+a',
                      '25:beta+a', '75:z+beta', '75:z+a', '75:beta+a', 'ours']
    p = [v.astype(float) for v in forecasts.values()]
    values = [*p[:-1], *(w*a+(1-w)*b for w in (.5, .25, .75) for a, b in combinations(p[:-1], 2)), p[-1]]
    np.testing.assert_allclose(matrix, np.stack([((v-truth)**2).mean(0) for v in values], axis=1), atol=1e-14)
    orders = np.random.default_rng(19).permuted(np.broadcast_to(np.arange(31), (1000, 31)), axis=1)
    np.testing.assert_allclose(shuffles, ((p[-1]-truth[orders])**2).mean((1, 2)), atol=1e-14)
    score.audit(forecasts, y, matrix, shuffles, np.random.default_rng(19))
    for array in (matrix[0], matrix[2], shuffles):
        array[-2] += .001
        with pytest.raises(ValueError):
            score.audit(forecasts, y, matrix, shuffles, np.random.default_rng(19))
        array[-2] -= .001
    with pytest.raises(ValueError):
        score.audit(forecasts, y, matrix, shuffles, np.random.default_rng(20))


def test_constant_outcomes_exact_pairs_and_single_rival():
    y = np.zeros((1, 6), int)
    field = {'zero': y, 'one': y+1, 'nominee': y+.5}
    for forecasts in (field, {'zero': y, 'nominee': y+.5}):
        labels, matrix, shuffles = score.losses(forecasts, y, np.random.default_rng(1))
        assert matrix.shape == (6, len(labels)) and matrix.min() == 0.
        np.testing.assert_array_equal(shuffles, np.zeros(1000))
        score.audit(forecasts, y, matrix, shuffles, np.random.default_rng(1))
        if len(forecasts) == 3:
            np.testing.assert_array_equal(matrix[:, labels.index('zero+one')], 0.)
        else:
            assert labels == ['zero', 'nominee']


@pytest.mark.parametrize('n', [5, 10, 15, 20, 768])
def test_top_decile_uses_exact_mass_and_splits_cutoff_ties(n):
    y = np.tile(np.arange(n)[:, None], (1, 6))
    p = (y+.5)/n
    p[:, 1] = 1-p[:, 1]
    p[:, 2] = .5
    p[:, 3] = 0.
    p[0, 3] = 1.
    p[1:4, 3] = .5
    actual = score.retrieval(p, y)
    # Integrate the sorted list, retaining the exact remaining fraction.
    t = score.percentile(y)[:, 0]
    mass = n/10
    weights = np.clip(mass-np.arange(n), 0, 1)
    np.testing.assert_allclose(actual[:3], [weights@t[::-1]/mass, weights@t/mass, .5])
    if n == 15:
        assert actual[3] == pytest.approx((t[0]+.5*t[1:4].mean())/1.5)
    np.testing.assert_allclose(score.retrieval(p[::-1], y[::-1]), actual)


def test_invalid_inputs():
    y = np.ones((8, 6), int)
    for bad in (y[:0], y[:, :-1], -y, y.astype(float)):
        with pytest.raises(ValueError):
            score.percentile(bad)
    for bad in (y[:-1], y*1.1, y*np.nan, -y):
        with pytest.raises(ValueError):
            score.retrieval(bad, y)
        with pytest.raises(ValueError):
            score.losses({'a': bad, 'b': y}, y, np.random.default_rng(0))
    for names in (('only',), ('a+b', 'b'), ('25:a', 'b'), ('a', ' ')):
        with pytest.raises(ValueError):
            score.losses(dict.fromkeys(names, y), y, np.random.default_rng(0))
