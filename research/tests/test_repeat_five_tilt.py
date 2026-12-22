import numpy as np
import pytest
import torch

from scripts.repeat_five_grid import cdf, criterion as ordinary
from scripts.repeat_five_cumulative import Cumulative
from scripts.repeat_five_tilt import (Tilt, masses, adjust, risk, criterion, estimate,
                                      adapt, METHODS, GRID)


def batch(n=96):
    rng = torch.Generator().manual_seed(524)
    x = torch.randint(25, (3, n+7, 5), generator=rng).double()
    y = torch.randint(25, (3, n+7, 6), generator=rng).double()
    y[:, :, 0] = 0
    y[:, 0, -1] = 9000
    return x, y[:, :n], y[:, n:]


@pytest.mark.parametrize('n', [96, 128])
def test_original_cdf_and_loss_are_preserved(n):
    torch.manual_seed(515)
    x, ref, y = batch(n)
    original = Cumulative().double()
    model = Tilt().double()
    assert model.load_state_dict(original.state_dict(), strict=False).missing_keys == ['strength']
    logits = original(x, ref)
    base = cdf(logits.softmax(-1), ref)
    freq = masses(logits, ref)
    assert freq.shape == (*y.shape, 65) and freq.min() >= 0
    torch.testing.assert_close(freq.sum(-1), torch.ones_like(y))
    torch.testing.assert_close(freq.cumsum(-1)[..., :-1], base, atol=1e-12, rtol=0.)
    shifted, plain = model(x, ref)
    torch.testing.assert_close(plain, base, atol=1e-12, rtol=0.)
    torch.testing.assert_close(risk(plain, y), ordinary(logits, ref, y))
    torch.testing.assert_close(criterion((shifted, plain), ref, y), .5*(risk(plain, y)+risk(shifted, y)))


def test_tilt_by_explicit_sum_and_fixed_support():
    rng = np.random.default_rng(42)
    p = rng.dirichlet(np.ones(65), size=(2, 6))
    p[..., 1] += p[..., 0]
    p[..., 0] = 0.
    r = rng.normal(size=(2, 6, 64))
    scale = np.arange(6.)[:, None]
    change = np.stack([(r[..., j:] * np.diff(np.log1p(GRID))[j:]).sum(-1) for j in range(65)], -1)
    raw = p * np.exp(change*scale)
    expected = raw.cumsum(-1)[..., :-1] / raw.sum(-1, keepdims=True)
    actual = adjust(torch.tensor(p), torch.tensor(r), torch.tensor(scale))
    np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0.)
    assert (actual[..., 0] == 0).all()


def test_training_gradients_include_strength_and_both_maps():
    torch.manual_seed(524)
    model = Tilt().double()
    x, ref, y = batch()
    loss = criterion(model(x, ref), ref, y)
    loss.backward()
    for par in model.parameters():
        assert par.grad is not None and torch.isfinite(par.grad).all()
    assert model.strength.grad.norm() > 0
    a, b = model.maps.weight.grad.chunk(2)
    assert a.norm() > 0 and b.norm() > 0
    with torch.no_grad():
        scale = model.strength
        base = scale.clone()
        step = 1e-5
        def at(d):
            scale.copy_(base + d)
            return criterion(model(x, ref), ref, y)
        fd = (at(step) - at(-step)) / (2 * step)
        torch.testing.assert_close(fd, scale.grad.sum(), atol=1e-9, rtol=1e-6)


def test_ragged_cohort_replays_hidden_labels_and_full_solve():
    torch.manual_seed(516)
    x, ref, _ = batch(128)
    model = Tilt().double().eval()
    outputs, gap = estimate(model, list(x), ref)
    assert gap < 1e-9
    shifted, plain = model(x, ref)
    torch.testing.assert_close(torch.stack([v['joint'] for v in outputs]), shifted)
    torch.testing.assert_close(torch.stack([v['plain'] for v in outputs]), plain)
    uneven = [x[0],x[1,:-1],x[2,:-2]]
    outputs, gap = estimate(model, uneven, ref)
    assert gap < 1e-9
    order = [2,0,1]
    shuffled, _ = estimate(model, [uneven[i] for i in order], ref[order])
    for i, original in enumerate(order):
        for key in ('joint','plain','half','shared','private'):
            est = shuffled[i][key]
            assert est.shape == (7-original, 6, 64)
            assert est.min() >= 0 and est.max() <= 1.+1e-12 and est.diff(dim=-1).min() >= -1e-12
            torch.testing.assert_close(est, outputs[original][key], atol=1e-10, rtol=0.)
    assert METHODS[-1]=='tilt_joint' and len(set(METHODS))==8


def test_only_paired_adaptation_and_exact_draws():
    from scripts.repeat_five_grid import adapt as earlier
    rng = torch.Generator().manual_seed(425)
    x,y = [torch.randint(9, (8,128,d), generator=rng) for d in (5,6)]
    model = Tilt()
    _, trace = adapt(model, x, y, 47001, steps=2)
    _, old = earlier(Cumulative(), x, y, 47001, steps=2)
    assert len(trace) == 2 and [a[0] for a in trace] == [b[0] for b in old]
    with pytest.raises(ValueError):
        adapt(model, x[:, :-1], y, 47001, steps=1)
