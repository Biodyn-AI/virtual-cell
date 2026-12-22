import pytest
import torch

from scripts.repeat_five_cumulative import Cumulative
from scripts.repeat_five_grid import criterion
from scripts.repeat_five_ordinal import bins
from scripts.repeat_five_prototypes import Prototypes, posterior, profiles, summaries


def examples(n=96):
    torch.manual_seed(545)
    x = torch.randint(0, 7, (3, n+32, 5)).double()
    y = torch.randint(0, 12, (3, n, 6)).double()
    return x, y


def test_pooled_variance_matches_augmented_samples():
    x, y = examples(64)
    memberships = torch.rand(3, 64, 12).double().softmax(-1)
    z = x[:, :64]
    for mode in ('joint', 'local', 'pooled'):
        mu, var = summaries(z, memberships, mode)
        for i in range(len(x)):
            for k in range(12):
                local = memberships[i, :, k]
                pooled = memberships[:, :, k].flatten()
                pooled = 8*pooled/pooled.sum()
                w = torch.cat((local*(mode!='pooled'), pooled*(mode!='local')))
                rows = torch.cat((z[i], z.flatten(0, 1)))
                direct = (w[:, None]*rows).sum(0)/w.sum()
                torch.testing.assert_close(mu[i, k], direct)
                spread = (w[:, None]*(rows-direct).square()).sum(0)/w.sum()
                torch.testing.assert_close(var[i, k], spread.clamp_min(.03))


def test_posterior_matches_component_loop_and_prior_is_uniform():
    x, y = examples()
    memberships = torch.randn(3, 96, 12).double().softmax(-1)
    z = x[:, :96]
    mu, var = summaries(z, memberships, 'joint')
    p = posterior(x[:, 96:], memberships, mu, var, .5)
    score = torch.stack([-.25*((x[:, 96:]-mu[:, k:k+1]).square()/var[:, k:k+1]
                               + var[:, k:k+1].log()).sum(-1) for k in range(12)], -1)
    direct = score.exp()*memberships.sum(1)[:, None]
    torch.testing.assert_close(p, direct/direct.sum(-1, keepdim=True))
    prior = posterior(x[:, 96:], memberships, mu, var, 0.)
    prob = profiles(prior, memberships, bins(y)[0])
    torch.testing.assert_close(prob, torch.full_like(prob, 1/16))


@pytest.mark.parametrize('n', [64, 96, 128])
def test_masked_source_replay_permutations_and_gradients(n):
    x, y = examples(n)
    # The 64-row adapter is for inference and its replay reports scalar discrepancies.
    net = Prototypes().double().requires_grad_(n != 64)
    result = net(x, y)
    assert result.shape == (3, 32, 6, 16)
    tolerance = dict(atol=1.e-10, rtol=0.)
    if n != 64:
        base = Cumulative().double()
        base.load_state_dict({k: v for k, v in net.state_dict().items() if k in base.state_dict()})
        torch.testing.assert_close(net(x, y, 'disabled'), base(x, y), **tolerance)
    order = torch.randperm(n)
    torch.testing.assert_close(net(torch.cat((x[:, order], x[:, n:]), 1), y[:, order]), result, **tolerance)
    torch.testing.assert_close(net(x.flip(0), y.flip(0)), result.flip(0), **tolerance)
    q = torch.randperm(32)
    torch.testing.assert_close(net(torch.cat((x[:, :n], x[:, n:][:, q]), 1), y), result[:, q], **tolerance)
    replay, gap = net.checked(x, y)
    assert gap < 1.e-9
    for name in ('joint', 'rotated', 'local', 'pooled', 'disabled'):
        torch.testing.assert_close(replay[name], net(x, y, name), **tolerance)
    if n != 64:
        criterion(result, y, y[:, :32]).backward()
        for v in net.parameters():
            assert v.grad is not None and torch.isfinite(v.grad).all()
        assert net.phenotypes[0].weight.grad.norm() > 0 and net.visible.weight.grad.norm() > 0


def test_tied_phenotypes_have_no_effect():
    x, y = examples()
    net = Prototypes().double()
    y.zero_()
    torch.testing.assert_close(net(x, y), net(x, y, 'disabled'), rtol=0., atol=1e-12)
    with pytest.raises(ValueError):
        net(x, y[:, :-1])
    y[0, 0, 0] = torch.nan
    with pytest.raises(ValueError):
        net(x, y)
