import pytest
import torch

from scripts.repeat_context_net import contextual, episodes, shift
from scripts.repeat_surface_capture import CaptureEstimator


def example():
    torch.manual_seed(234)
    baseline = CaptureEstimator(head='mixture')
    labeled = torch.randint(0,200,(2,128,27)).float()
    visible = torch.randint(0,200,(2,58,20)).float()
    return baseline, labeled, visible


def test_prior_preserved_before_updates():
    model, ref, query = example()
    with torch.no_grad():
        old = model(ref, query)
        network = contextual(model)
        torch.testing.assert_close(network(ref, query), old, rtol=0, atol=0)
    network(ref, query).mean().backward()
    assert network.project.residual.weight.grad.abs().max().item() > 0


def test_learned_context_respects_packet_boundaries_and_permutation():
    model, ref, query = example()
    net = contextual(model)
    with torch.no_grad():
        net.project.residual.weight.normal_(0, .03)
        output = net(ref, query)
        assert output.shape == (2,58,7,64)
        assert output.min() >= 0 and output.max() <= 1 and output.diff().min() >= -1.e-6
        order = torch.randperm(query.shape[1])
        shuffled = net(ref.flip(1),query[:,order])
        torch.testing.assert_close(shuffled,output[:,order],atol=2.e-6,rtol=0.)
        query[1].zero_()
        ref[1].zero_()
        torch.testing.assert_close(net(ref, query)[0], output[0],rtol=0.,atol=0.)
        query[0,1:].zero_()
        assert (net(ref,query)[0,0] - output[0,0]).abs().max() > 1.e-4


def test_distinct_episode_cells_donor_sampling_and_count_shift():
    sizes = torch.tensor([600,513])
    table = torch.arange(sizes.sum())[:,None].expand(-1,27).float()
    samples = episodes(table,sizes,torch.tensor([0.,1.]),5,512)
    assert samples.shape == (5,512,27)
    assert samples.min() >= 600 and samples.max() < 1113
    assert all(len(torch.unique(row[:,0])) == 512 for row in samples)
    changed = shift(samples)
    assert changed.shape == samples.shape
    assert torch.equal(changed,changed.round()) and torch.isfinite(changed).all() and changed.min() >= 0
    with pytest.raises(ValueError):
        episodes(table,sizes,torch.tensor([1.,0.]),5,514)
