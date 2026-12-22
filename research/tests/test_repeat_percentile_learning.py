"""Only six visible markers enter the zero-reference percentile predictor."""
import numpy as np
import pytest
import torch

from scripts import repeat_percentile_learning as learn


def test_ties_and_order():
    x = torch.tensor([[[9., 7.], [1., 7.], [9., 7.], [5., 7.]]])
    rank, tie = learn.ranks(x)
    torch.testing.assert_close(rank[0, :, 0], torch.tensor([.75, .125, .75, .375]))
    torch.testing.assert_close(tie[0, :, 0], torch.tensor([.5, .25, .5, .25]))
    assert (rank[:, :, 1] == .5).all() and (tie[:, :, 1] == 1).all()


def test_latent_pairwise_probability():
    p = torch.tensor([[[[.25, .75]], [[.75, .25]], [[.4, .6]]]])
    wins = torch.tensor([[.5, 0.], [1., .5]])
    brute = torch.einsum('bnti,ij,bmtj->bntm', p, wins, p).mean(-1)
    torch.testing.assert_close(learn.relative(p), brute)
    torch.testing.assert_close(learn.relative(p).mean(1), torch.tensor([[.5]]))


@pytest.mark.parametrize('arm', ['ordinal','direct','flat','natural'])
def test_order_equivariant_and_independent_across_people(arm):
    torch.manual_seed(1)
    model = learn.Network(arm)
    x = torch.randint(0, 100, (2, 43, 6)).float()
    forecast, logits = model(x)
    assert forecast.shape == (2, 43, 6) and 0 <= forecast.min() <= forecast.max() <= 1
    assert (logits is None) == (arm in ('direct', 'flat'))
    order = torch.randperm(43)
    torch.testing.assert_close(forecast[1, order], model(x[1:, order])[0][0], atol=2e-6, rtol=0.)
    assert model(torch.zeros_like(x))[0].isfinite().all()
    with pytest.raises(ValueError):
        model(torch.zeros((2, 43, 12)))


def test_sampling_keeps_hidden_measurements_out_of_views():
    x = torch.randint(0, 50, (4, 256, 6)).float()
    y = torch.zeros_like(x)
    for step in (0, 1, 2):
        torch.manual_seed(145)
        a = learn.measure(x, y, step)
        torch.manual_seed(145)
        b = learn.measure(x, y + 100, step)
        assert torch.equal(a[0], b[0])
        assert not torch.equal(a[1], b[1])


def test_historical_sample_selection():
    panels = {k: np.arange(302*13).reshape(302, 13) for k in ('one','two')}
    x, y = learn.select(panels)
    assert x.shape == y.shape == (2, 256, 6)
    assert np.unique(x[0, :, 0]).size == 256
    assert (x % 13 == [0,1,2,3,5,6]).all() and (y % 13 == [7,8,9,10,11,12]).all()
    assert np.array_equal(x, learn.select(panels)[0])


def test_small_fit_and_reload():
    torch.set_num_threads(1)
    cells = np.random.default_rng(42).integers(0, 20, (3, 256, 6))
    states = learn.train(cells, cells, [1/3]*3, 123, steps=3, batch=2)
    assert set(states) == set(learn.ARMS)
    for key in learn.ARMS:
        net = learn.Network(key)
        net.load_state_dict(states[key])
        assert all(torch.isfinite(p).all() for p in net.parameters())
