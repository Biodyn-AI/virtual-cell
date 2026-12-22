import pytest
import torch

from scripts.repeat_five_ellipsoid import Ellipsoid, covariance, density
from scripts.repeat_five_prototypes import Prototypes, summaries


def example(n):
    torch.manual_seed(549)
    return torch.randint(0, 10, (3, n+32, 5)).double(), torch.randint(0, 10, (3, n, 6)).double()


@pytest.mark.parametrize('mode', ['joint', 'local', 'pooled'])
def test_full_moment_matches_weighted_sample_loop(mode):
    x, _ = example(64)
    z = x[:, :64] / 10
    z[:, :, 0] = 1.
    z[:, :, 2] = z[:, :, 1]
    soft = torch.randn(3, 64, 4, dtype=z.dtype).softmax(-1)
    mean, cov = covariance(z, soft, mode)
    old_mean, old_var = summaries(z, soft, mode)
    torch.testing.assert_close(mean, old_mean)
    torch.testing.assert_close(cov.diagonal(dim1=-2, dim2=-1), old_var)
    for i in range(len(x)):
        for k in range(4):
            group = soft[:, :, k].flatten()
            w = torch.cat((soft[i, :, k]*(mode != 'pooled'), 8*group/group.sum()*(mode != 'local')))
            pts = torch.cat((z[i], z.flatten(0, 1)))
            centered = pts - (pts*w[:, None]).sum(0)/w.sum()
            raw = (centered.T*w) @ centered / w.sum()
            target = .5*raw + torch.diag(raw.diag().clamp_min(.03) - .5*raw.diag())
            torch.testing.assert_close(cov[i, k], target)
    assert torch.linalg.eigvalsh(cov).min() >= .015-1.e-12
    assert (cov[:, :, 1, 2] > 0).all()


def test_log_density_recognizes_correlated_and_anticorrelated_profiles():
    x = torch.tensor([[[1., 1.], [1., -1.]]], dtype=torch.float64)
    mu = torch.zeros_like(x)
    cov = x.new_tensor([[[[1., .4], [.4, 1.]], [[1., -.4], [-.4, 1.]]]])
    value, gap = density(x, mu, cov, check=True)
    reference = torch.distributions.MultivariateNormal(mu, covariance_matrix=cov)
    truth = reference.log_prob(x[:, :, None]) + torch.log(x.new_tensor(2*torch.pi))
    torch.testing.assert_close(value, truth)
    assert gap < 1.e-12
    assert value[0, 0, 0] > value[0, 0, 1] and value[0, 1, 1] > value[0, 1, 0]


@pytest.mark.parametrize('n', [64, 96, 128])
def test_off_diagonal_effect_replay_and_permutations(n):
    x, y = example(n)
    net = Ellipsoid().double().requires_grad_(n != 64)
    prior = Prototypes().double().requires_grad_(False)
    prior.load_state_dict(net.state_dict(), strict=True)
    base = net(x, y)
    assert base.shape == (3, 32, 6, 16)
    assert not torch.allclose(base, prior(x, y))
    tolerance = dict(atol=1.e-10, rtol=0.)
    torch.testing.assert_close(net(x, y, 'diagonal'), prior(x, y), **tolerance)
    order = torch.randperm(n)
    torch.testing.assert_close(net(torch.cat((x[:, order], x[:, n:]), 1), y[:, order]), base, **tolerance)
    torch.testing.assert_close(net(x.flip(0), y.flip(0)), base.flip(0), **tolerance)
    q = torch.randperm(32)
    torch.testing.assert_close(net(torch.cat((x[:, :n], x[:, n:][:, q]), 1), y), base[:, q], **tolerance)
    replay, gap = net.checked(x, y)
    assert set(replay) == {'joint', 'diagonal', 'local', 'pooled', 'rotated'} and gap < 1.e-9
    for name, value in replay.items():
        torch.testing.assert_close(value, net(x, y, name), **tolerance)
    if n == 128:
        base.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        assert net.phenotypes[-1].weight.grad.norm() > 0 and net.visible.weight.grad.norm() > 0
