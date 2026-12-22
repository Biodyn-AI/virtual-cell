import numpy as np
import pytest
import torch

from scripts import repeat_pattern_learning as model
from scripts.repeat_pattern_target import thresholds, product, codes


def test_threshold_and_marginals_match_nonlearned_calculation():
    torch.manual_seed(331)
    counts = torch.randint(0, 60, (3, 256, 13)).float()
    ref, q, cut, code = model.packet(counts)
    for i, sample in enumerate(counts.long().numpy()):
        expected = thresholds(sample[:128, 7:])
        np.testing.assert_array_equal(cut[i], expected)
        np.testing.assert_array_equal(code[i], codes(sample[128:, 7:], expected))
    counts[:, 128:, 7:] = 0
    second = model.packet(counts)
    for item, same in zip((ref, q, cut), second[:3]):
        assert torch.equal(item, same)
    with pytest.raises(ValueError):
        model.packet(counts[:, :255])


def test_identity_init_and_permutation_equivariance():
    torch.manual_seed(36)
    ref, q, cut, _ = model.packet(torch.randint(0, 40, (2, 256, 13)).float())
    p = .05 + .9 * torch.rand(2, 128, 6)
    net = model.Pattern()
    out = net(ref, q, cut, p)
    expected = product(p[0].numpy())
    assert list(out) == list(model.ARMS)
    for key in ('factorized', 'pattern'):
        np.testing.assert_allclose(out[key][0].softmax(-1).detach().numpy(), expected, atol=1e-6)
    with torch.no_grad():
        net.adjust.weight.normal_(0, .03)
    changed = net(ref, q, cut, p)
    assert not torch.equal(changed['factorized'], changed['pattern'])
    shuffled = net(ref.flip(1), q.flip(1), cut, p.flip(1))
    for k in changed:
        torch.testing.assert_close(shuffled[k].flip(1), changed[k], atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        net(ref[:, :16], q, cut, p)


def test_one_step_reload_and_frozen_marginal():
    torch.manual_seed(44)
    teachers = [model.channel.network().eval()]
    panels = {'sample': torch.randint(0, 50, (260, 13)).numpy()}
    net = model.Pattern()
    net.load_state_dict(model.train(panels, [1.], teachers, 'stable', steps=1, batch=2))
    assert all(v.grad is None for v in teachers[0].parameters())
    assert net.adjust.weight.abs().sum() > 0
    x = torch.zeros(1, 128, 13)
    q = torch.ones(1, 128, 7)
    cut = torch.zeros(1, 6)
    p = model.marginal(teachers, x, q, cut)
    for prediction in net(x, q, cut, p).values():
        assert prediction.shape == (1, 128, 64) and torch.isfinite(prediction).all()
