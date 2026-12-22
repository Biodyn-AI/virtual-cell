import pytest
import torch

from scripts import repeat_five_paired_update as joint
from scripts.repeat_five_local_prototypes import GRID, adapt, loss
from scripts.repeat_five_prototypes import Prototypes


def tensors():
    torch.manual_seed(564)
    x = torch.randint(25, (8, 64, 5))
    y = torch.randint(30, (8, 64, 6))
    return x, y


def test_loss_and_gradient_equal_explicit_distinct_pairs():
    _, y = tensors()
    a, b = [torch.randn(8, 5, 6, 16, dtype=torch.float64, requires_grad=True) for _ in range(2)]
    measured, held = y[:, :48], y[:, 48:53]
    value = joint.paired_loss(a, b, measured, held)
    base, cdf = loss((a+b)/2, measured, held)
    thresholds = torch.as_tensor(GRID)
    widths = thresholds.double().log1p().diff()
    err = cdf-(held[..., None] <= thresholds[:-1]).double()
    i, j = torch.triu_indices(5, 5, 1)
    pairs = ((err[:, i]-err[:, j]).square()@widths).mean()/2
    exact = (base+pairs)/2
    torch.testing.assert_close(value, exact, atol=1e-13, rtol=0.)
    torch.testing.assert_close(joint.paired_loss(b, a, measured, held), value, atol=0., rtol=0.)
    g = torch.autograd.grad(value, (a, b))
    ref = torch.autograd.grad(exact, (a, b))
    for x, z in zip(g, ref, strict=True):
        torch.testing.assert_close(x, z, atol=1e-13, rtol=0.)
        assert x.abs().sum() > 0


def test_no_variance_from_single_cell_is_allowed():
    _, y = tensors()
    a = torch.zeros(8, 1, 6, 16)
    with pytest.raises(ValueError):
        joint.paired_loss(a, a, y[:, :48], y[:, 48:49])


def test_identical_errors_contribute_only_to_total_loss():
    _, y = tensors()
    a = torch.zeros(8, 5, 6, 16)
    held = torch.zeros(8, 5, 6)
    value = joint.paired_loss(a, a, y[:, :48], held)
    base, _ = loss(a, y[:, :48], held)
    torch.testing.assert_close(value, base/2)


def test_same_draws_as_previous_independent_updates_and_order_invariance():
    x, y = tensors()
    starts = [Prototypes(), Prototypes()]
    original = [model.influence.detach().clone() for model in starts]
    states, traces = joint.adapt_pair(starts, x, y, steps=2)
    other, again = joint.adapt_pair(starts[::-1], x, y, steps=2)
    assert traces == again
    for i, initial in enumerate(starts):
        _, old = adapt(initial, x, y, 47001+i, steps=2)
        assert [h for h, _ in old] == [h for h, _ in traces[i]]
        assert torch.equal(original[i], initial.influence)
        assert not torch.equal(original[i], states[i]['influence'])
        for k, v in states[i].items():
            assert torch.equal(v, other[1-i][k])


def test_first_step_averages_before_clipping():
    x, y = tensors()
    starts = [Prototypes(), Prototypes()]
    actual, _ = joint.adapt_pair(starts, x, y, steps=1)
    opt = [torch.optim.AdamW(net.parameters(), lr=.00005) for net in starts]
    terms = []
    for seed in (47001, 47002):
        gen = torch.Generator().manual_seed(seed)
        i = torch.randperm(8, generator=gen)[:, None]
        j = torch.rand(8, 64, generator=gen).argsort(1)
        support = y[i, j][:, :48].float()
        logits = [joint.predict(net, x[i, j].float(), support) for net in starts]
        terms.append(joint.paired_loss(*logits, support, y[i, j][:, 48:].float()))
    torch.stack(terms).mean().backward()
    for net, optimizer, state in zip(starts, opt, actual, strict=True):
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        for k, v in net.state_dict().items():
            torch.testing.assert_close(v, state[k], rtol=0., atol=2e-7)


def test_reject_incomplete_pairs_or_bad_inputs():
    x, y = tensors()
    model = Prototypes()
    with pytest.raises(ValueError):
        joint.adapt_pair([model], x, y, steps=1)
    with pytest.raises(ValueError):
        joint.adapt_pair([model, model], x[:7], y[:7], steps=1)
    with pytest.raises(ValueError):
        joint.adapt_pair([model, model], x, y, steps=0)
