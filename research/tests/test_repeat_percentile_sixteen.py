import numpy as np
import pytest
import torch

from scripts.repeat_percentile_learning import Network
from scripts.repeat_percentile_sixteen import Correction, count_ranks, features, fit, references


def sample():
    torch.manual_seed(4)
    return torch.randint(0, 9, (3, 43, 6)).float(), torch.randint(0, 6, (3, 16, 6)).float()


def test_reference_controls_change_only_the_prescribed_inputs():
    x, y = sample()
    arms = references(x, y)
    torch.testing.assert_close(arms['paired'], y)
    torch.testing.assert_close(arms['blind'], x[:, :16])
    torch.testing.assert_close(arms['rotated'][:, 1:], y[:, :-1])
    torch.testing.assert_close(arms['rotated'][:, 0], y[:, -1])
    with pytest.raises(ValueError):
        references(x, torch.cat([y, y], 1))


def test_equal_cells_ties_and_reference_reordering():
    x, y = sample()
    base = Network('direct').eval()
    model = Correction().eval()
    with torch.no_grad():
        model.out.weight.normal_(0, .1)
        p, z = features(base, x)
        pred = model(p, z, y)
        assert pred.shape == (3, 27, 6)
        assert pred.min() >= 0 and pred.max() <= 1
        ref = torch.randperm(16)
        query = torch.randperm(27)
        order = torch.cat([ref, query+16])
        replay = model(*features(base, x[:, order]), y[:, ref])
        torch.testing.assert_close(replay, pred[:, query], atol=2.e-6, rtol=0.)
        single = model(*features(base, x[:1]), y[:1])
        torch.testing.assert_close(single, pred[:1], atol=2.e-6, rtol=0.)
        for t in (0., 1., 1000.):
            same = model(*features(base, torch.full_like(x, t)), y)
            torch.testing.assert_close(same, torch.full_like(pred, .5))


def test_correction_starts_from_centered_direct_and_responds_to_pairing():
    x, y = sample()
    base = Network('direct')
    p, z = features(base, x)
    control = base(x)[0][:, 16:]
    model = Correction()
    torch.testing.assert_close(model(p, z, y), (.5 + control-control.mean(1, keepdim=True)).clip(0, 1))
    with torch.no_grad():
        model.out.weight.normal_(0, .1)
    assert not torch.allclose(model(p, z, y), model(p, z, y.roll(1, 1)))
    model(p, z, y).sum().backward()
    assert all(v.grad is None for v in base.parameters())


def test_rank_conversion_matches_direct_enumeration():
    rng = np.random.default_rng(42)
    prob = rng.dirichlet(np.ones(65), size=(9, 6))
    cdf = prob.cumsum(-1)[..., :-1]
    matrix = np.tril(np.ones((65, 65)), -1) + .5*np.eye(65)
    exact = np.einsum('nmk,kl,ml->nm', prob, matrix, prob.mean(0))
    np.testing.assert_allclose(count_ranks(cdf), exact, atol=1e-12)
    np.testing.assert_allclose(count_ranks(np.ones_like(cdf)), .5)
    np.testing.assert_allclose(count_ranks(np.zeros_like(cdf)), .5)
    with pytest.raises(ValueError):
        count_ranks(1-cdf)


def test_matched_fits_reproduce_and_do_not_change_base():
    rng = np.random.default_rng(8)
    x, y = rng.integers(10, size=(2, 4, 256, 6))
    owners = np.array([0, 1, 0, 1])
    base = Network('direct')
    original = {k:v.clone() for k,v in base.state_dict().items()}
    args = base, x, y, np.array([.5, .5]), owners, 225
    params, uses = fit(*args, steps=6, batch=2)
    replay, again = fit(*args, steps=6, batch=2)
    assert list(params) == ['blind', 'rotated', 'paired']
    assert uses.sum() == 12
    np.testing.assert_array_equal(uses, again)
    for k in params:
        for name, tensor in params[k].items():
            assert torch.equal(tensor, replay[k][name])
    assert not torch.equal(params['paired']['out.weight'], params['blind']['out.weight'])
    assert all(torch.equal(v, original[k]) for k, v in base.state_dict().items())
