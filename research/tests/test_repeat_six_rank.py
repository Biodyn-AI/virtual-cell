import pytest
import torch
from torch import nn

from scripts.repeat_pattern_learning import Pattern, packet
from scripts.repeat_six_rank import adapted, features


def direct(values):
    """Count smaller and equal observations directly for the small synthetic examples."""
    less = (values[:, None] < values[:, :, None]).to(values.dtype).mean(2)
    tied = (values[:, None] == values[:, :, None]).to(values.dtype).mean(2)
    return torch.cat((2*less + tied - 1, tied), dim=2)


def test_ranks_with_ties_constants_and_separate_specimens():
    torch.manual_seed(915)
    x = torch.randint(0, 5, (2, 173, 76)).double()
    x[:, :, 4] = 0
    x[0, :96, 21] = 0
    x[0, 96:128, 21] = 1
    observed = features(x, True)
    assert observed.shape == (2, 173, 26) and observed.dtype == x.dtype
    torch.testing.assert_close(observed[:, :, :14], direct(x[:, :, :7]))
    torch.testing.assert_close(observed[:, :128, 14:], direct(x[:, :128, 21:27]))
    assert torch.all(observed[:, :, 4] == 0) and torch.all(observed[:, :, 11] == 1)
    assert observed[0, 0, 14] == -.25 and observed[0, 0, 20] == .75
    assert observed[0, 127, 14] == .75 and observed[0, 127, 20] == .25
    shifted = x.exp() + torch.arange(76)
    shifted[1] = -3
    assert torch.equal(features(shifted, True)[0], observed[0])


@pytest.mark.parametrize('ranks', [True, False])
def test_query_hidden_inputs_are_excluded_and_control_keeps_scaled_logs(ranks):
    x = torch.randn(2, 256, 76)
    expected = features(x, ranks)
    assert torch.count_nonzero(expected[:, 128:, 14:]) == 0
    if not ranks:
        assert torch.equal(expected[:, :, :14], x[:, :, :14])
        assert torch.equal(expected[:, :128, 14:], x[:, :128, 21:33])
    x[:, 128:, 21:33] = float('nan')
    x[:, :, 14:21] = float('nan')
    x[:, :, 33:] = float('nan')
    assert torch.equal(features(x, ranks), expected)


@pytest.mark.parametrize('ranks', [True, False])
def test_zero_initialization_training_permutation_and_reload(ranks):
    torch.manual_seed(92)
    source = Pattern().eval()
    with torch.no_grad():
        source.adjust.weight.normal_(0, .03)
    ref, query, cut, _ = packet(torch.randint(0, 40, (2, 256, 13)).float())
    query = query[:, :37]
    query[:, :, 4] = 0
    ref[:, :, 4] = 0
    p = .05 + .9 * torch.rand(2, 37, 6)
    args = (ref, query, cut, p)
    network = adapted(source, ranks)
    assert not network.training and not network.project.training
    assert network.project.original is not source.project
    assert network.project.extra.bias is None and network.project.extra.weight.shape == (96, 26)
    assert torch.count_nonzero(network.project.extra.weight) == 0
    assert sum(t.numel() for t in network.parameters()) - sum(t.numel() for t in source.parameters()) == 2496
    baseline = source(*args)
    outputs = network(*args)
    assert all(torch.equal(value, baseline[k]) for k, value in outputs.items())
    outputs['pattern'].square().mean().backward()
    grad = network.project.extra.weight.grad
    assert torch.isfinite(grad).all() and grad[:, :14].abs().sum() > 0 and grad[:, 14:].abs().sum() > 0
    assert all(t.grad is None for t in source.parameters())
    with torch.no_grad():
        network.project.extra.weight.add_(grad, alpha=-.1)
        changed = network(*args)
        assert not torch.equal(changed['pattern'], baseline['pattern'])
        perm = torch.randperm(query.size(1))
        shuffled = network(ref, query[:, perm], cut, p[:, perm])
        restored = adapted(Pattern(), ranks)
        restored.load_state_dict(network.state_dict())
        recovered = restored.eval()(*args)
        for key in outputs:
            torch.testing.assert_close(shuffled[key], changed[key][:, perm], atol=1e-5, rtol=1e-5)
            assert torch.equal(recovered[key], changed[key])


def test_wrong_layout_rejected_and_project_dtype_preserved():
    net = Pattern().double()
    assert adapted(net, True).project.extra.weight.dtype == torch.float64
    for shape in [(76,), (1, 200, 75), (1, 127, 76)]:
        with pytest.raises(ValueError):
            features(torch.ones(shape), True)
    for wrong in (nn.Linear(74, 96), nn.Linear(76, 80)):
        net.project = wrong
        with pytest.raises(ValueError):
            adapted(net, True)
