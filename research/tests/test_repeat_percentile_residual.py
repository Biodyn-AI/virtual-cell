import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from scripts.repeat_percentile_residual import folds, update


def packet():
    rng = np.random.default_rng(42)
    x, y = rng.integers(10, size=(2, 128, 6))
    query = rng.integers(10, size=(37, 6))
    direct, count = rng.uniform(.25, .75, size=(2, 165, 6))
    return x, y, query, direct, count


def test_folds_hold_out_each_reference_once():
    groups = list(folds())
    assert len(groups) == 8
    for i, (train, test) in enumerate(groups):
        assert len(train) == 112 and len(test) == 16
        assert set(train).isdisjoint(test)
        assert sorted([*train, *test]) == list(range(128))
        np.testing.assert_array_equal(test, np.arange(16*i, 16*i+16))


def test_agrees_with_naive_unpenalized_intercept_system():
    x, y, q, d, p = packet()
    predictions = update(x, y, q, d, p)
    z = np.log1p(np.vstack((x, q)).astype(float))
    z /= z[:128].std(0).clip(.15)
    target = (rankdata(y, axis=0)-.5)/128
    start = .25*d + .75*p
    kernel = .0004*(np.exp(-cdist(z, z, 'sqeuclidean')/12) +
                    np.exp(-cdist(p, p, 'sqeuclidean')/.24))
    for j in range(6):
        linear = np.column_stack([p[:, j]-.5, d[:, j]-p[:, j]])
        both = .04*linear @ linear.T + kernel
        matrix = np.block([[both[:128, :128]+.06*np.eye(128), np.ones((128, 1))],
                           [np.ones((1, 128)), np.zeros((1, 1))]])
        beta = np.linalg.solve(matrix, np.r_[target[:, j]-start[:128, j], 0])
        predicted = start[128:, j] + both[128:, :128] @ beta[:-1] + beta[-1]
        np.testing.assert_allclose(predictions['residual'][:, j],
                                   (predicted-predicted.mean()+.5).clip(0, 1), atol=1e-12)


def test_reference_and_query_permutations_preserve_unshifted_predictions():
    x, y, q, d, p = packet()
    order = np.r_[127:-1:-1, 164:127:-1]
    expected = update(x, y, q, d, p)
    reverse = update(x[::-1], y[::-1], q[::-1], d[order], p[order])
    for name in expected:
        if name != 'misaligned':
            np.testing.assert_allclose(reverse[name], expected[name][::-1], atol=1e-12)
    assert not np.allclose(expected['misaligned'], expected['residual'])


def test_constant_columns_and_invalid_packets():
    x, y, q, d, p = packet()
    for v in update(x*0, y*0, q*0, d*0+.5, p*0+.5).values():
        np.testing.assert_allclose(v, .5)
    with pytest.raises(ValueError):
        update(x[:-1], y, q, d, p)
    with pytest.raises(ValueError):
        update(x, y, q, d, p*99)
