"""Direct checks of discrete predictive calibration for protein counts."""
import numpy as np
from scripts import repeat_panel_pooled_pit as pit


def test_discrete_calibration():
    # A perfectly calibrated discrete predictor has a uniform randomized transform.
    cdf = np.broadcast_to(np.r_[.25, .75, np.full(62, .75)], (3, 1, 64))
    values = np.asarray([[0], [1], [8000]])
    curves = pit.probability_coordinates(cdf, values)[:, 0]
    np.testing.assert_allclose(np.array([.25, .5, .25]) @ curves, np.linspace(0, 1, 17))
    assert curves[0, 2] == .5 and curves[2, 14] == .5
    gap = pit.probability_coordinates(np.full((1, 1, 64), .5), np.array([[1]]))
    np.testing.assert_array_equal(gap[0, 0], np.arange(17) >= 8)


def test_reference_block_never_predicts_itself():
    import torch

    class Sum(torch.nn.Module):
        def forward(self, ref, query):
            return ref[..., 20].sum(1)[:, None, None, None].expand(-1, query.shape[1], 7, 64) / 1000

    x = np.zeros((128, 20))
    query = np.ones((768, 20))
    y = np.zeros((128, 7))
    y[37, 0] = 100
    held, full = pit.forecasts([Sum(), Sum()], dict(x=x, y=y, query=query))
    assert held.shape == (128, 7, 64) and full.shape == (768, 7, 64)
    assert np.all(held[32:48] == 0)
    np.testing.assert_allclose(held[:32], .1)
    np.testing.assert_allclose(full, .1)


def test_interpolation_preserves_counts_and_order():
    p = np.sort(np.random.default_rng(128).random((4, 7, 64)), axis=-1)
    p[..., 0], p[..., -1] = 0., 1.
    knots = np.linspace(0, 1, 17)
    line = np.broadcast_to(knots, (4, 7, 17))
    np.testing.assert_allclose(pit.interpolate(p, line), p)
    expected = np.interp(p.ravel(), knots, knots**2).reshape(p.shape)
    actual = pit.interpolate(p, line**2)
    np.testing.assert_allclose(actual, expected)
    assert np.min(np.diff(actual, axis=-1)) >= 0


def test_forest_leaf_probabilities_and_query_exchange():
    rng = np.random.default_rng(3)
    x = rng.random((300, 74))
    y = rng.integers(0, 40, size=(300, 7))
    curves = np.sort(rng.random((300, 7, 17)), axis=2)
    curves[..., 0], curves[..., -1] = 0., 1.
    q = x[:9].copy()
    baseline = np.sort(rng.random((9, 7, 64)), axis=-1)
    bank = pit.train(x, y, curves, trees=3)
    proposals = pit.apply(bank, q, baseline, curves[:128].mean(0))
    reverse = pit.apply(bank, q[::-1], baseline[::-1], curves[:128].mean(0))
    assert list(proposals) == list(pit.METHODS)
    for k, pred in proposals.items():
        assert pred.shape == baseline.shape
        assert pred.min() >= 0 and pred.max() <= 1 and np.diff(pred, axis=-1).min() >= -1e-14
        np.testing.assert_allclose(pred, reverse[k][::-1], atol=1e-12)
    forest = bank['direct']['extra_full'][0]
    observed = y[..., None] <= pit.GRID[:-1]
    direct = np.mean([[observed[t.apply(x) == leaf].mean(0) for leaf in t.apply(q)]
                      for t in forest.estimators_], axis=0)
    np.testing.assert_allclose(proposals['extra_full'], direct)
