import numpy as np
import pytest
import torch

from scripts.repeat_percentile_context_size import paired, adapt


def test_only_context_size_changes_between_training_arms():
    x = torch.arange(3*128*6).view(3, 128, 6).float()
    small, large, q, y = paired(x, x+100, 8)
    assert large.shape == (8, 96, 13) and q.shape == (8, 32, 7)
    assert torch.equal(large[:, :64], small)
    assert torch.equal(y-100, q[:, :, [0, 1, 2, 3, 5, 6]])
    assert torch.equal(large[:, :, 7:]-100, large[:, :, [0, 1, 2, 3, 5, 6]])
    assert not large[:, :, 4].any() and not q[:, :, 4].any()
    for ref, test in zip(large, q, strict=True):
        rows = torch.cat([ref[:, 0], test[:, 0]])/6
        assert rows.unique().numel() == 128 and (rows//128).unique().numel() == 1


def test_only_the_two_reference_banks_can_change_the_two_updates():
    class Probe(torch.nn.Linear):
        def forward(self, ref, query):
            # A network ignoring the context must have identical updates.
            return (torch.linspace(-2., 2., 64)-super().forward(query).unsqueeze(-1)).sigmoid()

    net = Probe(20, 7).eval()
    x, y = np.random.default_rng(128).integers(0, 10, size=(2, 3, 128, 6))
    states = adapt(net, x, y, 44, steps=3)
    assert set(states) == {'context64', 'context96'}
    for k in states['context64']:
        assert torch.equal(states['context64'][k], states['context96'][k])
    assert not torch.equal(net.weight, states['context64']['weight'])
    with pytest.raises(ValueError):
        adapt(net, x[:, :96], y[:, :96], 0, steps=1)
