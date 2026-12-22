import pytest
import torch

from scripts import repeat_channel_learning as channel


def test_reallocation_preserves_quartiles_and_participant():
    torch.manual_seed(9)
    x = torch.rand(3, 128, 7)
    moved = channel.reallocate(x, torch.ones((3, 1, 7), dtype=torch.bool))
    assert not torch.equal(x, moved)
    for j in range(7):
        other = [k for k in range(7) if k != j]
        by_depth = x[:, :, other].log1p().mean(2).argsort(1)
        original = x[:, :, j].gather(1, by_depth).reshape(3, 4, 32)
        new = moved[:, :, j].gather(1, by_depth).reshape(3, 4, 32)
        torch.testing.assert_close(original.sort().values, new.sort().values, rtol=0, atol=0)


def test_ties_and_single_replacement():
    torch.manual_seed(24)
    x = torch.zeros(2, 128, 7)
    x[:, :, 3] = torch.arange(128)
    mask = torch.zeros(2, 1, 7, dtype=torch.bool)
    mask[0, 0, 3] = True
    moved = channel.reallocate(x, mask)
    assert torch.equal(moved[1], x[1])
    assert not torch.equal(moved[0], x[0])
    assert torch.equal(moved.sort(1).values, x.sort(1).values)


def test_shift_cannot_use_responses_or_other_half():
    torch.manual_seed(20)
    x = torch.randint(0, 20, (20, 256, 13)).float()
    torch.manual_seed(90)
    before = channel.shifted(x)
    torch.manual_seed(90)
    other = x.clone()
    other[:, :, 7:] = 0
    after = channel.shifted(other)
    assert torch.equal(before[:, :, 7:], x[:, :, 7:])
    assert torch.equal(before[:, :, :7], after[:, :, :7])
    assert not torch.equal(before, x)
    torch.manual_seed(90)
    other[:, 128:, :7] = 100
    changed = channel.shifted(other)
    assert torch.equal(after[:, :128], changed[:, :128])
    for h in (slice(128), slice(128, None)):
        assert torch.equal(before[:, h].sort(1).values, x[:, h].sort(1).values)


def test_malformed_panel_rejected():
    with pytest.raises(ValueError):
        channel.reallocate(torch.ones(3, 128, 8), torch.ones(3, 1, 7, dtype=torch.bool))
    with pytest.raises(ValueError):
        channel.shifted(torch.ones(2, 128, 13))


def test_matched_training_state_reloads():
    torch.manual_seed(52)
    panels = {'sample': torch.randint(0, 20, (300, 13)).numpy()}
    net = channel.network()
    weights = channel.train(panels, [1.], net, 'stable', steps=1, batch=2)
    assert set(weights) == {'base', 'shift'}
    for state in weights.values():
        test = channel.network()
        test.load_state_dict(state)
        p = test(torch.ones(1, 128, 13), torch.ones(1, 12, 7))
        assert p.shape == (1, 12, 6, 64)
        assert torch.isfinite(p).all() and torch.diff(p).min() >= -1e-5
