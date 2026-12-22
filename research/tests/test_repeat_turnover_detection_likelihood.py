import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_detection_likelihood import channel_estimates, observed_fraction


def test_censored_normal_conditional_median_has_half_the_mass_below_limit():
    rng = np.random.default_rng(814)
    x = rng.normal(3.0, 0.7, 1600)
    y = 0.9 * x + 0.2 + rng.normal(0.0, 0.35, len(x))
    limit = 2.8
    fit = np.arange(len(x)) < 1000
    observed = np.where(y < limit, np.nan, y)
    bank, pars = channel_estimates(x, observed, fit, limit)
    query = np.flatnonzero(~fit & ~np.isfinite(observed))
    mean = pars["intercept"] + pars["slope"] * (x[query] - pars["location"])
    mass = ndtr((bank["tobit"][query] - mean) / pars["sigma"])
    np.testing.assert_allclose(mass, ndtr((limit - mean) / pars["sigma"]) / 2)
    assert (
        np.abs(bank["tobit"][query] - y[query]).mean()
        < np.abs(bank["half_limit"][query] - y[query]).mean()
    )
    assert abs(pars["slope"] - 0.9) < 0.08
    assert abs(pars["sigma"] - 0.35) < 0.05


def test_held_channel_truth_does_not_change_fit_and_native_ratio_is_preserved():
    rng = np.random.default_rng(42)
    x = rng.normal(size=120)
    y = x + rng.normal(size=120)
    fit = np.arange(120) < 70
    y[:30] = np.nan
    pred, first = channel_estimates(x, y, fit, 0.0)
    y[~fit] += 90
    _, second = channel_estimates(x, y, fit, 0.0)
    assert first == second
    assert np.isfinite(pred["tobit"]).all()
    early = np.array([0.75, np.nan, np.nan, np.nan])
    old = np.array([2.0, 1.0, np.nan, np.nan])
    new = np.array([2.0, np.nan, 0.0, np.nan])
    recovered = observed_fraction(early, old, new, np.zeros(4), np.zeros(4), 0.0)
    np.testing.assert_allclose(
        recovered, [0.75, 1 / (1 + np.exp(-1)), 0.5, np.nan], equal_nan=True
    )
