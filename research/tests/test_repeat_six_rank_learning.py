"""Paired adaptation on historical simulated measurement shifts."""
import numpy as np
import pytest
import torch

from scripts import repeat_six_rank_learning as learning
from scripts.repeat_pattern_learning import Pattern


def test_no_query_outcome_in_the_features():
    cells = torch.randint(0, 100, (4, 256, 13)).float()
    changed = cells.clone()
    changed[:, 128:, 7:] = 300.
    changed[:, :, 4] = 800.
    for step in (0, 1, 2):
        torch.manual_seed(7)
        a = learning.example(cells, step)
        torch.manual_seed(7)
        b = learning.example(changed, step)
        for x, y in zip(a[:3], b[:3], strict=True):
            assert torch.equal(x, y)
        assert not a[0][:, :, 4].any() and not a[1][:, :, 4].any()
        assert a[-1].shape == (4, 128, 64)
        torch.testing.assert_close(a[-1].sum(-1), torch.ones(4, 128))
        assert not torch.equal(a[-1], b[-1])


def test_pair_receives_identical_training_before_adapter_updates():
    class Teacher(torch.nn.Module):
        def forward(self, ref, query):
            return torch.full((*query.shape[:2], 6, 64), .5)

    counts = np.arange(256*13, dtype=float).reshape(256, 13) % 17
    torch.set_num_threads(1)
    frozen = Pattern()
    before = frozen.project.weight.detach().clone()
    states = learning.train({'a': counts}, [1.], frozen, [Teacher()], 'stable', steps=2, batch=1)
    assert torch.equal(before, frozen.project.weight)
    assert set(states) == {'repeat', 'rank'}
    for key in states:
        net = learning.adapted(Pattern(), key == 'rank')
        net.load_state_dict(states[key])
        assert all(torch.isfinite(p).all() for p in net.parameters())
    assert any(not torch.equal(p, states['rank'][k]) for k, p in states['repeat'].items())


def test_no_empty_training():
    with pytest.raises(ValueError):
        learning.train({}, [], Pattern(), [], 'spectrum', steps=0, batch=0)
