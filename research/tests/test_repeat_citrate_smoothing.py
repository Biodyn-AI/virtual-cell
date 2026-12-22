"""Check both known limits and exclusion of every held donor outcome."""
import numpy as np
import pytest

from scripts.repeat_citrate_joint import forecast as previous
from scripts.repeat_citrate_share import endpoints
from scripts.repeat_citrate_smoothing import forecast, templates


def example():
    rng = np.random.default_rng(286)
    donors = np.arange(36)//3
    x = rng.random((len(donors), 17))
    mass = rng.uniform(.002, .2, len(x))
    p = rng.dirichlet(np.ones(6), (len(x), 6))
    weights = np.array([.1, .2, .05, .3, .1, .15])
    y = np.einsum('ijk,j->ik', p, weights)+(1.-weights.sum())/6.
    return x, y, p, mass, donors, donors == 0


def test_identify_six_templates_and_exclude_whole_donor():
    x, y, p, mass, donors, held = example()
    q, w = forecast(x, y, p, mass, donors, held)
    np.testing.assert_allclose(q, y[held], atol=1e-10)
    np.testing.assert_allclose(w, [.1, .2, .05, .3, .1, .15], atol=1e-10)
    y[held] = np.nan
    np.testing.assert_array_equal(q, forecast(x, y, p, mass, donors, held)[0])
    with pytest.raises(ValueError):
        forecast(x, y, p, mass, donors, np.arange(len(y)) == 1)


def test_smoothed_only_and_duplicate_templates_reconstruct_previous_model():
    x, y, p, mass, donors, held = example()
    q, w = previous(x, y, p[:, :3], mass, donors, held)
    actual, beta = forecast(x, y, p[:, :3], mass, donors, held)
    np.testing.assert_allclose(q, actual, atol=1e-10)
    np.testing.assert_allclose(w, beta, atol=1e-10)
    p[:, 3:] = p[:, :3]
    duplicate, _ = forecast(x, y, p, mass, donors, held)
    np.testing.assert_allclose(duplicate, q, atol=1e-10)


def test_templates_match_previous_endpoints_and_turn_off_smoothing():
    fit = dict(median_labeled_malate=.08, malate_shape=[.2, .4, .3, .1],
               oxaloacetate_share=.7)
    x = np.array([[.9, .06, .02, .02, .95, .04, .01, 0., 0., .94]])
    p = templates(fit, x)
    np.testing.assert_allclose(p[:, 1:3], endpoints(fit, x)[:, :, 1:]/.06)
    np.testing.assert_allclose(p[:, 4:6], endpoints(dict(fit, median_labeled_malate=0.), x)[:, :, 1:]/.06)
    np.testing.assert_allclose(p.sum(-1), 1.)
    assert p[0, 0, -1] > 0. and p[0, 3, -1] == 0.
