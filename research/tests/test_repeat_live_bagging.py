"""Check the compressed fit against literal resampling of whole recordings."""

import numpy as np
import pytest

from scripts.repeat_live_bagging import moments, weights
from scripts.repeat_live_separate import fit


def panel():
    rng = np.random.default_rng(42)
    field = np.repeat([3, 5, 9], [9, 17, 15])
    hour = rng.integers(1, 4, len(field))
    prob = rng.uniform(size=(len(field), 4))
    return prob, field, hour, rng.integers(0, 2, len(field))


def test_recording_error_decomposition():
    p, field, hour, y = panel()
    parts = moments(p, field, hour, y)
    for k, unit in enumerate(np.unique(field)):
        residual = (p - y[:, None])[field == unit]
        np.testing.assert_allclose(parts[k].sum(0), residual.T @ residual / len(residual))
    np.testing.assert_allclose(weights(parts, np.ones((1, 3))), fit(p, field, hour, y), atol=1e-10)


def test_literal_recording_bootstrap():
    p, field, hour, y = panel()
    draws = np.array([[2, 1, 0], [1, 0, 2], [0, 3, 0], [1, 1, 1]])
    for separate in (True, False):
        fits = []
        for counts in draws:
            selection = np.repeat(np.unique(field), counts)
            groups = [np.flatnonzero(field == k) for k in selection]
            rows = np.concatenate(groups)
            labels = np.repeat(np.arange(len(groups)), list(map(len, groups)))
            fits.append(fit(p[rows], labels, hour[rows], y[rows], separate=separate))
        estimate = weights(moments(p, field, hour, y), draws, separate=separate)
        np.testing.assert_allclose(estimate, np.mean(fits, 0), atol=1e-10)


def test_invalid_inputs():
    p, field, hour, y = panel()
    with pytest.raises(ValueError):
        moments(p, field, hour, y + 2)
    with pytest.raises(ValueError):
        moments(p, field, hour, y[:-1])
    parts = moments(p, field, hour, y)
    for draw in ([[2, 0, 0]], [[2, 1]], [[-1, 2, 2]], [[.5, 1.5, 1]], []):
        with pytest.raises(ValueError):
            weights(parts, draw)
