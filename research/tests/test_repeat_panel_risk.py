"""Checks for calibration-only measures of prediction reliability."""
import numpy as np
import pytest

from scripts import repeat_panel_risk as risk


def example():
    rng = np.random.default_rng(128)
    x = rng.poisson(3, (128, 7))
    q = rng.poisson(3, (32, 7))
    p = np.sort(rng.uniform(size=(128, 6, 64)), axis=2)
    truth = rng.poisson(3, (128, 6))[..., None] <= risk.GRID[:-1]
    bank = np.sort(rng.uniform(size=(5, len(q), 6, 64)), axis=3)
    return x, q, p, truth - p, bank


def test_reference_and_query_permutations():
    x, q, p, e, bank = example()
    expected = risk.diagnostics(x, q, p, e, bank)
    assert expected.shape[:2] == (len(q), 6)
    assert np.abs(expected).max() <= 3
    np.testing.assert_allclose(risk.diagnostics(x[::-1], q, p[::-1], e[::-1], bank), expected, atol=1e-10)
    np.testing.assert_allclose(risk.diagnostics(x, q[::-1], p, e, bank[:, ::-1]), expected[::-1], atol=1e-10)


def test_constant_and_duplicate_forecasts():
    x, q, p, e, bank = example()
    x.fill(2)
    q.fill(2)
    p.fill(1)
    e.fill(0)
    bank.fill(1)
    measures = risk.diagnostics(x, q, p, e, bank)
    assert np.isfinite(measures).all()
    np.testing.assert_array_equal(measures[..., -3:], 0)


def test_signed_alignment_favors_correction_and_reverses():
    x, q, p, e, bank = example()
    # Make the first channel determine both the paired error and the public-model change.
    x[:, 0] = np.arange(128) % 2
    q[:] = x[:32]
    e[:] = (x[:, 0, None, None] - .5) * .5
    bank[:2] = .5
    bank[2:] = .5 + e[:32]
    stats = risk.diagnostics(x, q, p, e, bank)
    assert stats[..., -3:].mean(axis=(0, 1)).min() > .1
    reverse = risk.diagnostics(x, q, p, -e, bank)
    np.testing.assert_allclose(reverse[..., -3:], -stats[..., -3:])


def test_subset_or_changed_panel_fails():
    x, q, p, e, bank = example()
    with pytest.raises(ValueError):
        risk.diagnostics(x[1:], q, p, e, bank)
    with pytest.raises(ValueError):
        risk.diagnostics(x, q, p, e, bank[:4])


def test_historical_fit_excludes_entire_study():
    rng = np.random.default_rng(83)
    sites = np.repeat(['A', 'B', 'C', 'D'], [2, 1, 3, 1])
    z = rng.normal(size=(len(sites), 3, 6, 29))
    z[..., 0] = 1.
    # Each scoring example integrates errors over 64 thresholds.
    err = rng.normal(scale=.05, size=(len(sites), 3, 6, 5, 64))
    gram = err @ err.swapaxes(-1, -2)
    first = risk.train(z, gram, sites, 'A')
    gram[sites == 'A'] *= 1e5
    z[sites == 'A'] = 1e5
    second = risk.train(z, gram, sites, 'A')
    assert first == second and set(first) == set(risk.ARMS)
    for name in first:
        assert np.shape(first[name]) == (len(risk.columns(name, z)), 5)
