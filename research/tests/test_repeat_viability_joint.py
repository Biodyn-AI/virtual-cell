"""One model, balanced source weights, distinct masks and exchangeable drug order."""
import numpy as np
import pytest

from scripts.repeat_viability_joint import fit, weights, predict


def test_weights():
    pairs = ['a', 'a', 'b', 'c', 'c']
    ids = [0, 0, 0, 1, 1]
    np.testing.assert_allclose(weights(pairs, ids), [.125, .125, .25, .25, .25])
    np.testing.assert_allclose(weights(pairs, ids, balance=False), [1/6, 1/6, 1/3, 1/6, 1/6])


def test_serialization_and_transposition():
    rng = np.random.default_rng(315)
    x = rng.uniform(30., 99., (6, 2, 3))
    x[:3, :, 0] = 100.
    x[3:, :, 0] = 110.
    y = rng.uniform(0., 105., (6, 3, 3))
    labels = [0, 0, 0, 1, 1, 1]
    for key in ('joint', 'no_indicator', 'no_excess', 'equal_pair', 'neither'):
        model = fit(x, y, list('abccde'), labels, key, steps=3, seeds=(10,))
        actual = predict(model, x, labels, key)
        flipped = predict(model, x[::-1, ::-1], labels[::-1], key)
        np.testing.assert_allclose(actual, flipped[::-1].transpose(0, 2, 1), atol=5.e-5, rtol=0.)
        np.testing.assert_allclose(actual[:3], predict(model, x[:3], [0]*3, key), atol=5.e-5)
        assert np.isfinite(actual).all() and actual.shape == y.shape


def test_invalid_training():
    x = np.ones((3, 2, 3))
    y = np.ones((3, 3, 3))
    for labels, mode in [([1], 'joint'), ([0, 0, 1], 'other')]:
        with pytest.raises(ValueError):
            fit(x, y, list('abc'), labels, mode, steps=1)
