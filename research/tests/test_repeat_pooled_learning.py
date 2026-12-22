import numpy as np
import pytest
import torch

from scripts import repeat_pooled_learning as learn
from scripts.repeat_sparse_distill import new_model, sparse


def test_tied_midrank_is_centered_and_participant_local():
    log = torch.tensor([[[1.,5.],[1.,6.],[3.,5.],[4.,5.]],[[7.,7.]]*4])
    values = learn.midrank(log)
    torch.testing.assert_close(values[0],torch.tensor([[-.5,-.25],[-.5,.75],[.25,-.25],[.75,-.25]]))
    assert not values[1].any()
    assert not values.sum(1).any()


def test_depth_uses_exactly_the_seven_observed_channels():
    values = torch.ones(1,4,7)
    values[0,-1] += 2
    values[0,-1,1] += 6
    context = learn.context(values)
    assert context.shape==(1,4,29)
    torch.testing.assert_close(context[0,:,-1],torch.tensor([-.5,-.5,-.5,1.5]))
    np.testing.assert_array_equal(context[0,:,7:14][:,[0,2,3,4,5,6]],0.)


def example():
    return (torch.randint(0,20,(1,128,13)).float(),torch.randint(0,20,(1,19,7)).float())


def test_initialization_is_identical_and_new_features_do_not_see_labels():
    torch.manual_seed(87)
    ref,x = example()
    original = new_model()
    model = learn.adapted(original)
    expected = sparse(original,ref,x)
    actual = sparse(model,ref,x)
    torch.testing.assert_close(expected,actual,atol=0,rtol=0)
    actual.mean().backward()
    assert model.project.extra.weight.grad.abs().sum()>0
    captured = []
    handle = model.project.extra.register_forward_pre_hook(lambda module,args:captured.append(args[0].clone()))
    sparse(model,ref,x)
    ref[:,:,7:] += 100
    sparse(model,ref,x)
    handle.remove()
    torch.testing.assert_close(captured[0],captured[1],atol=0,rtol=0)
    torch.testing.assert_close(captured[0],learn.context(torch.cat([ref[:,:,:7],x],1).log1p()))


def test_query_order_does_not_change_fitted_forecasts():
    torch.manual_seed(89)
    ref,x = example()
    model = learn.adapted(new_model()).eval()
    with torch.no_grad():
        model.project.extra.weight.normal_(0,.05)
        first = sparse(model,ref,x)
        perm = torch.randperm(x.shape[1])
        shuffled = sparse(model,ref,x[:,perm])
    torch.testing.assert_close(first[:,perm],shuffled,atol=2e-6,rtol=2e-6)
    assert torch.all(first.diff(dim=-1)>=-1e-6)


def test_paired_training_updates_both_branches_and_does_not_change_parent():
    torch.manual_seed(1)
    net = new_model()
    initial = net.output[1].weight.detach().clone()
    training = {'MGBad':np.ones((256,27),np.int32)}
    with pytest.raises(ValueError):
        learn.train(training,net,'stable',2,1)
    panels = {'P1_X':np.random.default_rng(4).integers(0,40,(512,27))}
    fitted = learn.train(panels,net,'stable',2,1)
    torch.testing.assert_close(net.output[1].weight,initial)
    assert list(fitted)==['continued','pooled']
    assert fitted['pooled']['project.extra.weight'].abs().sum()>0
    assert not torch.equal(initial,fitted['continued']['output.1.weight'])
