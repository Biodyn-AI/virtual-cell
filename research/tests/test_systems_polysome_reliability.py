"""Synthetic tests for the local total RNA proxy experiment."""
import numpy as np
import pytest

from scripts import systems_polysome_reliability as trial


def test_monotone_symmetric_mapping_with_interpolation():
    changes = np.arange(1, 3201, dtype=float)
    query = np.array([-1000., -100., 0., 100., 1000.])
    np.testing.assert_allclose(trial.curve(changes, .5 * changes, query), .5 * query)
    np.testing.assert_allclose(trial.curve(changes, -changes, query), 0.)
    np.testing.assert_allclose(trial.curve(changes * 0, changes, query), 0.)
    np.testing.assert_allclose(trial.curve(np.ones(1000), np.ones(1000), query), np.sign(query))
    rng = np.random.default_rng(42)
    estimate = trial.curve(changes, rng.normal(size=len(changes)), query)
    assert np.all(np.diff(estimate) >= 0)


def test_weighted_absolute_slope():
    x = np.array([4., 1., -2., 0.])
    y = np.array([3., 15., 0., 100.])
    assert trial.slopes(x, y)[1] == pytest.approx(.75)
    for slope in np.arange(-3, 5, .01):
        assert np.abs(y - .75 * x).sum() <= np.abs(y - slope * x).sum() + 1.e-10
    assert trial.slopes(x * 0, y) == (0., 0.)


@pytest.mark.parametrize('r', [2, 3])
@pytest.mark.parametrize('q', [.1, 1.])
def test_query_changes_cannot_enter_training_or_forecasts(r, q):
    rng = np.random.default_rng(56)
    inputs = rng.poisson(25, size=(r, 128, 3)).astype(float)
    bio = rng.normal(size=(128, 8))
    test = np.arange(128) % 4 == 2
    train, labels, query = trial.split(inputs, test, q, bio)
    assert train.shape == (96 * r, 16)
    levels = np.log2(1 + inputs[:, ~test] / (q * np.median(inputs[:, ~test], axis=1, keepdims=True)))
    d = levels[:, :, 2] - levels[:, :, 0]
    for k in range(r):
        np.testing.assert_allclose(labels.reshape(r, -1)[k], d[np.arange(r) != k].mean(0))
    assert query.shape == (r, 32, 16)
    altered = inputs.copy()
    altered[1:, test] *= 10000.
    train2, labels2, query2 = trial.split(altered, test, q, bio)
    np.testing.assert_equal(train, train2)
    np.testing.assert_equal(labels, labels2)
    np.testing.assert_equal(query[0], query2[0])
    pred, _ = trial.estimate(train, labels, query)
    pred2, _ = trial.estimate(train2, labels2, query2)
    np.testing.assert_allclose(pred[:, 0], pred2[:, 0], atol=1e-12)
    assert pred.shape == (32, r, 7)


def test_corrupt_packets_and_group_fallback():
    samples = np.zeros((2, 8, 3))
    with pytest.raises(ValueError):
        trial.split(samples, np.arange(8) < 4, .1, np.zeros((8, 8)))
    rng = np.random.default_rng(17)
    train = rng.normal(size=(200, 16))
    query = rng.normal(size=(2, 20, 16))
    pred, _ = trial.estimate(train, train[:, 3], query)
    np.testing.assert_array_equal(pred[:, :, 0], pred[:, :, 1])


def test_exclusion_and_reselection_on_stale_original():
    rng = np.random.default_rng(77)
    estimates = rng.normal(size=(120, 2, 16))
    truth = rng.normal(size=(120, 2))
    reference = rng.normal(size=(120, 2))
    summary = trial.assess(estimates, truth, reference, np.arange(120) % 6)
    assert len(summary['mae']) == 377
    assert len(summary['comparisons']['all']['omissions']) == 6
    m = summary['mae']
    standalone = {name: m[name] for name in trial.LABELS}
    older = dict(list(standalone.items())[:9])
    previous = min(np.mean(np.abs(a * estimates[:, :, i] + (1-a) * estimates[:, :, j] - truth))
                   for i in range(len(older)) for j in range(len(older)) for a in (.25, .5, .75))
    assert m[summary['comparisons']['original']['best']] == pytest.approx(previous)
    assert trial.NOMINEE not in summary['comparisons']['separate']['best']
