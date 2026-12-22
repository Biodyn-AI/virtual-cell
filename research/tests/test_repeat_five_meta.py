from copy import deepcopy

import numpy as np
import torch
from torch.func import functional_call

from scripts.repeat_five_meta import METHODS, adapt, fits, train
from scripts.repeat_five_press import objective
from scripts.repeat_five_rank import RankNet
from scripts.repeat_five_shared import Shared


def example():
    torch.manual_seed(415)
    model = Shared(RankNet()).double()
    return model,torch.randint(9,(3,46,5)).double(),torch.randint(11,(3,24,6)).double()


def test_functional_updates_match_literal_copy_and_keep_original():
    model,x,y = example()
    initial = deepcopy(model)
    other = deepcopy(model)
    x = x[:,:24]
    for _ in range(2):
        other.zero_grad()
        loss = objective(other,x,y,'press')
        loss.backward()
        with torch.no_grad():
            for w in other.parameters():
                g = w.grad
                w -= .0008*g/(g.square().mean()+1.e-14).sqrt()
    params = adapt(model,x,y,2)
    for k,v in model.named_parameters():
        torch.testing.assert_close(params[k],other.state_dict()[k],atol=2.e-14,rtol=0.)
        assert torch.equal(v,initial.state_dict()[k]) and v.grad is None


def test_outer_gradient_through_two_steps_matches_finite_difference():
    model,x,y = example()
    def loss(track):
        params = adapt(model,x[:,:24],y,2,learn=track)
        query = functional_call(model,params,(x,y))[0]
        return (query-x[:,24:,:1]/10).square().mean()
    w = model.base.start.weight
    grad = torch.autograd.grad(loss(True),w)[0]
    direction = grad/grad.norm()
    def displaced(amount):
        before = w.detach().clone()
        with torch.no_grad():
            w.add_(amount*direction)
        value = loss(False).item()
        with torch.no_grad():
            w.copy_(before)
        return value
    step = 1.e-6
    numerical = (displaced(step)-displaced(-step))/(2*step)
    assert abs(numerical-grad.norm().item()) < 2.e-7


def test_permutations_preserve_updates_and_zero_steps_use_original():
    model,x,y = example()
    for k,v in adapt(model,x[:,:24],y,0).items():
        assert torch.equal(v,model.state_dict()[k])
    order = torch.randperm(24)
    original = adapt(model,x[:,:24],y,2)
    changed = adapt(model,x.flip(0)[:,order],y.flip(0)[:,order],2)
    for k,v in original.items():
        torch.testing.assert_close(v,changed[k],atol=2.e-11,rtol=0.)


def test_paired_training_replicates_without_changing_parent():
    model,_,_ = example()
    rng = np.random.default_rng(42)
    x,y = [rng.integers(10,size=(8,256,p)) for p in (5,6)]
    model.float()
    initial = deepcopy(model.state_dict())
    def replay():
        return train(model,x,y,np.zeros(8),np.ones(8),np.arange(8),41501,steps=2,tail=2,every=1)
    first,trace = replay()
    other,repeat = replay()
    assert trace==repeat and len(trace)==2 and len(first)==2 and trace[0][1]!=trace[0][2]
    for key,v in initial.items():
        assert torch.equal(model.state_dict()[key],v)
        assert all(torch.equal(u[key],w[key]) for u,w in zip(first,other,strict=True))
    assert any(not torch.equal(first[0][k],first[1][k]) for k in initial)


def test_meta_calibration_has_only_designated_columns():
    rng = np.random.default_rng(51)
    x = rng.normal(size=(4,135,99))
    grams = dict(zip('abcd',x.transpose(0,2,1)@x,strict=True))
    weights = fits(grams,'b')
    grams['b'][:] = np.nan
    repeat = fits(grams,'b')
    assert tuple(weights)==METHODS[7:] and len(weights)==6
    for (name,w),ids in zip(weights.items(),([96,97],[91],[91,92],[91,94],[91,95],[91,93]),strict=True):
        np.testing.assert_array_equal(w,repeat[name])
        np.testing.assert_array_equal(np.flatnonzero(w),np.r_[:91,ids])
