from copy import deepcopy

import numpy as np
import pytest
import torch
from scipy.optimize import minimize

from scripts.repeat_five_duration import (encode, retained, objective, train, weights, contrasts,
                                         predict_path, METHODS)
from scripts.repeat_five_press import deleted
from scripts.repeat_five_rank import RankNet
from scripts.repeat_five_shared import Shared


def example():
    torch.manual_seed(101)
    net = Shared(RankNet())
    x = torch.randint(0,10,(8,128,5)).float()
    y = torch.randint(0,7,(8,128,6)).float()
    queries = [torch.randint(0,10,(27+i,5)).float() for i in range(len(x))]
    return net,x,y,queries


def test_cache_matches_full_design_loss_and_remaining_gradients():
    net,x,y,q = example()
    net.double()
    x,y = x.double(),y.double()
    context = encode(net,x,[v.double() for v in q])
    z,labels = retained(context,y,2)
    assert not z.requires_grad
    measured = objective(net,z,labels)
    measured.backward()
    direct = deepcopy(net)
    direct.zero_grad(set_to_none=True)
    records = []
    for i,visible in enumerate(x):
        order = torch.cat([visible[:64],visible[96:],visible[64:96],q[i].double()])
        records.append(direct.design(order[None],labels[i:i+1]))
    a,b = [torch.cat(items) for items in zip(*(r[0] for r in records),strict=True)]
    residual = torch.cat([r[1] for r in records])
    expected = deleted(a,b,residual).square().mean()
    expected.backward()
    torch.testing.assert_close(measured,expected,rtol=0.,atol=1.e-13)
    for (name,p),(_,s) in zip(net.named_parameters(),direct.named_parameters(),strict=True):
        if name.startswith(('base.start','base.blocks.0','base.pool')):
            assert p.grad is None
        else:
            assert p.grad is not None
            torch.testing.assert_close(p.grad,s.grad,rtol=0.,atol=3.e-12)


def test_treatment_of_excluded_labels_and_frozen_parameters():
    model,x,y,q = example()
    h = encode(model,x,q)
    z,labels = retained(h,y,1)
    y[:,32:64] = 10000
    again = retained(h,y,1)
    assert all(torch.equal(a,b) for a,b in zip((z,labels),again,strict=True))
    assert labels.max()<10000 and labels.shape==(8,96,6)
    with pytest.raises(ValueError):
        retained(h,y,4)
    first = train(model,z,labels,123,ends=(2,4,6,8),period=1)
    second = train(model,*again,123,ends=(2,4,6,8),period=1)
    assert len(first)==4
    for v,w in zip(first,second,strict=True):
        assert all(torch.equal(v[k],w[k]) for k in v)
        for k,r in model.state_dict().items():
            if k.startswith(('base.start','base.blocks.0','base.pool')):
                assert torch.equal(v[k],r)
    assert not torch.equal(first[-1]['shared.weight'],first[0]['shared.weight'])
    original = predict_path(model,first,x,y,q,1)
    y[:,32:64] = 8
    future = predict_path(model,second,x,y,q,1)
    for left,right in zip(original,future,strict=True):
        assert left.shape==(4,32,6)
        np.testing.assert_array_equal(left,right)
    assert [a.shape for a in predict_path(model,first,x,y,q,None)]==[(4,len(v),6) for v in q]


def test_best_duration_with_and_without_binding_limit():
    rng = np.random.default_rng(128)
    x = rng.normal(size=(8,128,6,4))*.1
    for target in (np.zeros(4),np.array([.1,.2,-.4,.15]),np.array([2.,1.,.4,-1.])):
        y = x@target
        def value(w):
            return ((y-x@w)**2).mean()+.00001*w@w
        expected = minimize(value,[0.]*4,bounds=[(0.,1.)]*4,method='SLSQP',
                            constraints={'type':'ineq','fun':lambda w:1-w.sum()},
                            options=dict(ftol=1.e-14,maxiter=500))
        assert expected.success
        w = weights(x,y)
        assert np.min(w)>=0 and w.sum()<=1+1.e-13
        assert abs(value(w)-expected.fun)<1.e-12
        if not np.any(target):np.testing.assert_array_equal(w,0.)


def test_distinct_controls_and_zero_update_tie():
    rng = np.random.default_rng(34)
    p = rng.random((4,50,6))*.3+.35
    p -= p.mean(1,keepdims=True)-.5
    parent,baseline = p[0],p[1]
    bank = contrasts(parent,baseline,p,np.zeros(4),np.full(4,.25))
    assert tuple(bank)==METHODS and len(bank)==11
    np.testing.assert_allclose(bank[METHODS[-1]],parent,atol=1.e-14,rtol=0.)
    np.testing.assert_allclose(bank['duration_equal'],bank['duration_shuffled'],atol=1.e-14,rtol=0.)
    assert all(np.max(abs(v.mean(0)-.5))<1.e-13 for v in bank.values())
