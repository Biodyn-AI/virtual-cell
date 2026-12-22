"""Synthetic controls for top-tenth membership using no paired query cells."""
import numpy as np
import pytest

from scripts import repeat_percentile_screen_baselines as screen
from scripts.repeat_percentile_baselines import _features


def panels():
    rng = np.random.default_rng(247)
    x = rng.poisson([.2, 1, 3, 5, 6, 8], (3, 256, 6))
    y = (x + rng.poisson(1, x.shape))[:, :, ::-1].copy()
    # Distinct count scales across specimens must not affect tail membership.
    y += 100 * np.arange(len(y))[:, None, None]
    y[:, :, 0] = 0
    return x, y, np.array([.15, .55, .30])


def test_weighted_ridge_matches_direct_fractional_ties_and_query_order():
    x, y, weight = panels()
    models = screen.fit(x, y, weight, small=True)
    query = x[0, :43].copy()
    scores = screen.predict(models, query)
    assert tuple(scores) == tuple(models) == screen.NAMES == (
        "screen_ridge", "screen_xgb", "screen_logit", "screen_light")
    assert models["screen_xgb"].objective == "reg:squarederror"
    assert models["screen_logit"].objective == "reg:logistic"
    for model in (models["screen_xgb"], models["screen_logit"], *models["screen_light"].estimators_):
        assert model.n_jobs == 1 and model.max_depth == 6 and model.random_state == 247
    reverse = screen.predict(models, query[::-1])
    for key, values in scores.items():
        assert values.shape == query.shape and values.dtype == np.float64
        assert 0. <= values.min() <= values.max() <= 1.
        np.testing.assert_allclose(values, reverse[key][::-1], atol=2e-6)
        np.testing.assert_allclose(values[:, 0], .1, atol=2e-6)

    labels = []
    for block in y:
        threshold = np.sort(block, axis=0)[-26]
        above = block > threshold
        tied = block == threshold
        labels.append(above + tied * ((25.6 - above.sum(0)) / tied.sum(0)))
    target = np.vstack(labels)
    w = np.repeat(weight / weight.mean(), 256)
    v = np.vstack([_features(a) for a in x]).astype(float)
    mean = np.average(v, axis=0, weights=w)
    scale = np.sqrt(np.average((v - mean)**2, axis=0, weights=w))
    scale[scale == 0] = 1.
    z = (v - mean) / scale
    beta = np.linalg.solve((z.T*w) @ z + 64*np.eye(v.shape[1]), (z.T*w) @ (target-.1))
    expected = .1 + ((_features(query) - mean) / scale) @ beta
    np.testing.assert_allclose(scores["screen_ridge"], expected.clip(0, 1), atol=2e-5, rtol=0.)


def test_all_models_learn_competing_fractional_labels_by_block_weight():
    # One tied group in each block gets 25.6/128 = 0.2, the other gets zero.
    counts = np.repeat([[0]*6, [1]*6], 128, axis=0)
    x = np.stack([counts, counts])
    y = np.stack([counts, 1-counts])
    for mass in ([.9, .1], [.1, .9]):
        models = screen.fit(x, y, mass, small=True)
        scores = screen.predict(models, counts)
        for values in scores.values():
            assert ((values[128:] - values[:128]) * (mass[0] - mass[1]) > 0).all()


def test_predict_clips_without_recentering():
    class Fixed:
        def predict(self, features):
            return np.tile([-.1, .1, .2, .5, 1., 1.1], (len(features), 1))

    query = np.zeros((3, 6), int)
    for values in screen.predict(dict.fromkeys(screen.NAMES, Fixed()), query).values():
        np.testing.assert_array_equal(values, [[0., .1, .2, .5, 1., 1.]]*3)


def test_reject_malformed_training_blocks_and_queries():
    x, y, w = panels()
    for invalid in [(x[:1], y, w), (x[:, :255], y[:, :255], w), (x, y.astype(float), w),
                    (-x, y, w), (x, y, w[:2]), (x, y, w*2), (x, y, [0., .5, .5]),
                    (x, y, [np.nan, .5, .5]), (x, y, [-.1, 1., .1])]:
        with pytest.raises(ValueError):
            screen.fit(*invalid, small=True)
    for query in (x, x[0, :0], x[0, :, :5], x[0].astype(float), -x[0]):
        with pytest.raises(ValueError):
            screen.predict(dict.fromkeys(screen.NAMES), query)
    with pytest.raises(ValueError):
        screen.predict({}, x[0])
