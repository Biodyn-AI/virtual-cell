"""Median error is expressed in measured counts, including observed overflow."""
import numpy as np
import pytest

from scripts.repeat_external_raw import raw_errors
from scripts.repeat_surface_score import GRID


def test_raw_medians_lower_tie_and_overflow():
    cdf = np.zeros((2, 2, 2, 64))
    cdf[0, :, :, 3:] = .5
    cdf[1, 0, :, 16:] = 1.
    truth = np.array([[0, 3], [4, 2200]], dtype=np.uint16)
    raw, logged = raw_errors(cdf, truth)
    expected = np.array([[[3, 3], [3, 3]], [[16, 16], [2048, 2048]]])
    assert np.array_equal(raw, np.abs(expected - truth).mean(1))
    np.testing.assert_allclose(logged, np.abs(np.log1p(expected) - np.log1p(truth.astype(float))).mean((1, 2)))
    assert GRID[-1] == 2048


@pytest.mark.parametrize('bad', [np.nan, -.1, 1.1])
def test_bad_forecast(bad):
    pred = np.zeros((1, 2, 1, 64))
    pred[0, 0, 0, 0] = bad
    with pytest.raises(ValueError):
        raw_errors(pred, np.zeros((2, 1), dtype=int))


def test_large_reversal_and_misalignment_fail():
    pred = np.zeros((1, 2, 1, 64))
    pred[..., 0] = .8
    with pytest.raises(ValueError):
        raw_errors(pred, np.zeros((2, 1), dtype=int))
    with pytest.raises(ValueError):
        raw_errors(pred, np.zeros((1, 2), dtype=int))
