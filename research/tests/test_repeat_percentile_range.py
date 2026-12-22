"""Broad count shifts train against the same sample draws as the previous network."""
import numpy as np
import torch

from scripts import repeat_percentile_learning as prior
from scripts import repeat_percentile_range as broad


def test_common_draws_and_visible_isolation():
    x = torch.arange(24*6).reshape(2, 12, 6).float()
    y = torch.zeros_like(x)
    torch.manual_seed(7)
    state = torch.random.get_rng_state().clone()
    a, b = broad.shift(x, y, 42)
    assert torch.equal(state, torch.random.get_rng_state())
    c, d = broad.shift(x, y+20, 42)
    assert torch.equal(a, c) and not torch.equal(b, d)
    assert torch.equal(a, a.floor()) and a.min() >= 0
    assert a.max() > x.max() or a.mean() < x.mean()


def test_training_reproduces_matched_control():
    torch.set_num_threads(1)
    x, y = np.random.default_rng(411).integers(0, 50, (2, 3, 32, 6))
    original = prior.train(x, y, [1/3]*3, 27, steps=4, batch=2)
    control, changed = broad.train(x, y, [1/3]*3, 27, steps=4, batch=2)
    assert set(changed) == set(control) == {'ordinal','direct'}
    for key in control:
        assert all(torch.equal(value,original[key][k]) for k,value in control[key].items())
        assert any(not torch.equal(value,changed[key][k]) for k,value in control[key].items())
