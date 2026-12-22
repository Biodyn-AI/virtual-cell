"""Synthetic weighted transfer with per-specimen midpoint ranks and no paired queries."""
import pickle

import numpy as np
import pytest

from scripts import repeat_percentile_baselines as baselines


def example():
    rng = np.random.default_rng(42)
    x = rng.poisson([0, 1, 2, 5, 6, 12], (3, 256, 6))
    y = (x + rng.poisson(1, x.shape))[:, :, ::-1]
    return x, y, np.array([.3, .5, .2])


def test_midpercentiles_and_ties_match_direct_comparisons():
    x, _, _ = example()
    specimen = x[0, :19]
    rank, ties = baselines._ranks(specimen)
    lower = (specimen[:, None] < specimen[None, :]).mean(0)
    equal = (specimen[:, None] == specimen[None, :]).mean(0)
    np.testing.assert_allclose(rank, lower + .5 * equal)
    np.testing.assert_allclose(ties, equal)
    np.testing.assert_allclose(rank.mean(0), .5)
    assert (rank[:, 0] == .5).all() and (ties[:, 0] == 1).all()


def test_fitted_field_predicts_every_marker_and_roundtrips():
    x, y, weight = example()
    models = baselines.fit(x, y, weight, small=True)
    assert tuple(models) == baselines.NAMES
    assert len(set(models)) == 7 and all('+' not in k and ':' not in k for k in models)
    query = x[0, :37].copy()
    field = baselines.predict(models, query)
    reverse = baselines.predict(pickle.loads(pickle.dumps(models)), query[::-1])
    assert tuple(field) == baselines.NAMES
    for k, values in field.items():
        assert values.shape == (37, 6) and values.dtype == np.float64
        assert 0 <= values.min() <= values.max() <= 1
        np.testing.assert_allclose(values, reverse[k][::-1], atol=1e-10)
        if k == 'constant':
            assert (values == .5).all()
        else:
            assert values.std(0).max() > .001
    for values in baselines.predict(models, np.zeros((1, 6), int)).values():
        np.testing.assert_array_equal(values, [[.5]*6])


def test_person_weights_and_within_person_labels():
    # Identical visible cells for two people. Counts in the second person's
    # hidden markers are larger in absolute terms but reverse the ranks.
    person = np.tile([[0]*6, [1]*6], (128, 1))
    x = np.stack([person, person, person])
    y = np.stack([person, 101 - person, np.zeros_like(person)])
    models = baselines.fit(x, y, [.8, .2, 0.], small=True)
    predictions = baselines.predict(models, person)
    for name in ('ridge', 'rbf_ridge'):
        values = predictions[name]
        assert np.all(values[0] < .45) and np.all(values[1] > .55)
        np.testing.assert_allclose(values.mean(0), .5, atol=1e-12)
    assert models['extra_trees'].n_jobs == models['random_forest'].n_jobs == 1
    assert models['xgb_regularized'].max_depth == 4 and models['xgb_flexible'].max_depth == 7


def test_prediction_centers_each_marker_before_clipping():
    class Fixed:
        def predict(self, features):
            return np.array([[0.] * 6, [0.] * 6, [1.] * 6]) + np.arange(6)

    field = baselines.predict(dict.fromkeys(baselines.NAMES, Fixed()), np.zeros((3, 6), int))
    for values in field.values():
        np.testing.assert_allclose(values, [[1/6] * 6, [1/6] * 6, [1.] * 6])


def test_reject_incomplete_counts_or_bad_weights():
    x, y, weight = example()
    for args in [(x[:, :-1], y[:, :-1], weight), (x, y[:, :, :5], weight), (x, y.astype(float), weight),
                 (-x, y, weight), (x, y, weight[:2]), (x, y, 2*weight), (x, y, [-.1, .2, .9]),
                 (x, y, [np.nan, 0, 1])]:
        with pytest.raises(ValueError):
            baselines.fit(*args, small=True)
    for query in [x, x[0, :, :5], x[0, :0], x[0].astype(float), -x[0]]:
        with pytest.raises(ValueError):
            baselines.predict(dict.fromkeys(baselines.NAMES), query)
