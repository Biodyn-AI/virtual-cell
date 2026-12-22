"""Timing labels, unchanged feature histories, and a matched binary control."""
import numpy as np
import pytest
import torch

from scripts.repeat_live_timing import intervals, design, fit_pair


def test_label_resolution_and_incomplete_track():
    np.testing.assert_array_equal(intervals(np.arange(-1, 9), 4), [0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    np.testing.assert_array_equal(intervals(np.arange(-1, 5), 2), [0, 0, 1, 2, 3, 4])
    with pytest.raises(ValueError):
        intervals(np.array([-1, 0, 5]), 2)


def test_later_measurements_do_not_influence_earlier_rows():
    rng = np.random.default_rng(16)
    sample = rng.normal(size=(120, 30))
    sample[:, 0] = np.repeat(np.arange(6)*2, 20)
    sample[:, 3] = 4.
    field = np.arange(len(sample)) % 2
    inputs = sample[:80], field[:80], sample[80:], field[80:]
    train, query = design(*inputs)
    sample[100:, 1:] += 80
    again, altered = design(*inputs)
    np.testing.assert_array_equal(again, train)
    np.testing.assert_array_equal(altered[:20], query[:20])
    assert not np.array_equal(altered[20:], query[20:])
    assert train.shape == (80, 49) and np.max(np.abs(altered)) <= 5.
    sample[79, 0] = 7
    with pytest.raises(ValueError):
        design(*inputs)


def test_time_and_binary_heads_have_same_initial_event_mass_and_replay():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(120, 10)).astype('f')
    q = rng.normal(size=(50, 10)).astype('f')
    y = rng.choice([0, 1, 2, 3, 4], len(x))
    before = fit_pair(x, y, q, seed=3, steps=0)
    np.testing.assert_allclose(before, ((y > 0).sum()+4)/(len(y)+5), atol=1e-6)
    probabilities = fit_pair(x, y, q, seed=3, steps=8)
    torch.manual_seed(19)
    replay = fit_pair(x, y, q, seed=3, steps=8)
    np.testing.assert_array_equal(probabilities, replay)
    assert probabilities.shape == (50, 2)
    assert 0 < probabilities.min() < probabilities.max() < 1
    assert not np.array_equal(*probabilities.T)
