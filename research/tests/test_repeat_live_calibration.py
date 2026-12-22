"""Independently check the weighted logistic objective and nonnegative slopes."""
import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit, logit
from scripts.repeat_live_calibration import fit, predict


def test_fit_matches_literal_recording_means_and_boundary():
    rng = np.random.default_rng(42)
    field = np.repeat([3, 5, 6], [30, 50, 25])
    p = rng.random((len(field), 3))
    y = (rng.random(len(field)) < .1+.35*p[:, 0]).astype(float)
    p[:, 1] = 1-y
    offset, weights = fit(p, field, y)
    center = logit(np.mean([y[field == k].mean() for k in np.unique(field)]))
    assert offset == pytest.approx(center)
    def cost(w):
        z = center+w[0]+(logit(p.clip(1.e-5, 1.-1.e-5))-center) @ w[1:]
        error = np.logaddexp(0., z)-z*y
        return len(y)*np.mean([error[field == k].mean() for k in np.unique(field)])+2*w@w
    opt = minimize(cost, np.zeros(4), bounds=[(None, None)]+[(0., None)]*3, method='SLSQP',
                   options={'ftol': 1.e-13})
    assert opt.success and weights[2] == pytest.approx(0., abs=1.e-9)
    np.testing.assert_allclose(weights, opt.x, atol=1e-6)
    expected = expit(center+weights[0]+(logit(p.clip(1.e-5, 1.-1.e-5))-center) @ weights[1:])
    np.testing.assert_allclose(predict(p, offset, weights), expected)


def test_later_values_cannot_change_predictions_and_invalid_scores_fail():
    x = np.linspace(0, 1, 200)[:, None]
    y = (x[:, 0] > .7).astype(int)
    params = fit(x, np.arange(200) % 4, y)
    early = predict(x[:5], *params)
    x[5:] = .2
    np.testing.assert_allclose(predict(x, *params)[:5], early, atol=1e-13)
    with pytest.raises(ValueError):
        fit(x+2, np.arange(200), y)
    with pytest.raises(ValueError):
        fit(x, np.arange(199), y)
    with pytest.raises(ValueError):
        fit(x, np.arange(200), y*0)
