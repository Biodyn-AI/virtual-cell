"""Verify the shared-reference predictor against explicit small matrix calculations."""
import numpy as np
import pytest
from scipy.linalg import block_diag, helmert
from scipy.special import softmax

from scripts.repeat_percentile_cohort import SCALES, fit, correct


def test_restricted_fit_matches_explicit_contrasts():
    rng = np.random.default_rng(16)
    design = rng.normal(size=(12, 4))
    gram = design @ design.T
    y = rng.normal(size=(12, 3))
    coef, likelihood = fit(gram, y, 4)
    h = block_diag(*([helmert(4)]*3))
    scores, plans = [], []
    for scale in SCALES:
        cov = h @ (np.eye(12)+scale*gram) @ h.T
        z = np.linalg.solve(cov, h @ y)
        scores.append(-.5*(np.linalg.slogdet(cov)[1]+9*np.log(((h @ y)*z).sum(0)/9)))
        plans.append(scale*h.T @ z)
    np.testing.assert_allclose(likelihood, scores, atol=1e-10)
    np.testing.assert_allclose(coef, (softmax(scores, axis=0)[:, None]*plans).sum(0), atol=1e-10)
    np.testing.assert_allclose(coef.reshape(3, 4, 3).sum(1), 0., atol=1e-12)


def test_constant_outcomes_and_independent_participant_offsets():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(10, 4))
    y = rng.random((10, 2))
    y[:, 1] = 3.
    a, scores = fit(x @ x.T, y, 5)
    b, _ = fit(x @ x.T, y+np.repeat([[.7], [-.3]], 5, axis=0), 5)
    np.testing.assert_allclose(a, b, atol=1.e-11)
    np.testing.assert_allclose(a[:, 1], 0., atol=1.e-12)
    assert np.isfinite(scores).all()
    with pytest.raises(ValueError):
        fit(x @ x.T, y[:-1], 5)


def test_other_people_change_the_pooled_forecast_but_no_local_forecast():
    rng = np.random.default_rng(8)
    features = [rng.normal(size=(n, 18)) for n in (141, 147)]
    counts = [rng.uniform(.1, .9, size=(len(a), 6)) for a in features]
    start = [np.full_like(a, .5) for a in counts]
    y = [(a[:128, :6]*12+50).clip(0, 100).astype(int) for a in features]
    def run(order, labels):
        return correct(*([arr[i] for i in order] for arr in (features, counts, start, labels)))[0]
    forecasts = run([0, 1], y)
    reverse = run([1, 0], y)
    altered = run([0, 1], [y[0], y[1][::-1]])
    for k, values in forecasts.items():
        assert values[0].shape == (13, 6) and values[1].shape == (19, 6)
        np.testing.assert_allclose(values[0], reverse[k][1], atol=1.e-10)
        assert np.min(values[0]) >= 0. and np.max(values[0]) <= 1.
    np.testing.assert_array_equal(forecasts['cohort_local'][0], altered['cohort_local'][0])
    assert not np.allclose(forecasts['cohort_joint'][0], altered['cohort_joint'][0])
