import numpy as np
import pytest

from scripts.repeat_ecar_compact import design, fit, predict


def sample():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(11, 8))
    y = 16+x[:, 0]+.15*x[:, 1]+rng.normal(size=11)
    return x, y


def test_native_channels_and_unit_basal_fallback():
    x, y = sample()
    np.testing.assert_array_equal(design(x).T, np.stack((x[:, 0], x[:, 1]-x[:, 2], x[:, 1], x[:, 3])))
    fit0 = fit([(x, 13+x[:, 0])], np.ones(1))
    np.testing.assert_allclose(fit0, [1., 0., 0., 0.], atol=1e-12)
    replay = fit([(x[::-1], y[::-1]+60.)], np.ones(1))
    np.testing.assert_allclose(replay, fit([(x, y)], np.ones(1)), atol=1e-12)


def test_hand_calculation_and_control_separation():
    x, y = sample()
    source = np.array([.85, .2, -.01, .5])
    bank = predict(source, [(x[:2], y[:2], x[2:])])[0]
    a, b = design(x[:2])
    center = (a+b)/2
    slope = (source+np.array([1., .3, 0., 1.]))/2
    slope[2] += slope[1]/4
    slope[1] /= 2
    for i, z in enumerate(design(x[2:])-center):
        diff = b-a
        h = sum(z[k]*diff[k]/s**2 for k, s in enumerate((3., 5.)))
        span = sum((diff[k]/s)**2 for k, s in enumerate((3., 5.)))
        old = y[:2].mean()+slope @ z
        expected = old+np.clip(h/(8+span), -.75, .75)*(y[1]-y[0]-slope @ diff)
        np.testing.assert_allclose(bank['compact'][i], expected, atol=1e-12)
        np.testing.assert_allclose(bank['compact_global'][i], old, atol=1e-12)


def test_order_independence_and_isolation_from_other_cultures():
    x, y = sample()
    model = fit([(x, y)], np.ones(1))
    a = predict(model, [(x[:2], y[:2], x[2:])])[0]
    b = predict(model, [(x[:2][::-1], y[:2][::-1], x[2:][::-1]), (x[:2], y[:2]+100, x[2:])])[0]
    assert len(a) == 6
    for k in a:
        np.testing.assert_allclose(a[k], b[k][::-1], atol=1e-12)
    with pytest.raises(ValueError):
        predict(model, [(x[:2], y, x[2:])])
    with pytest.raises(ValueError):
        fit([(x, y)], np.zeros(1))
