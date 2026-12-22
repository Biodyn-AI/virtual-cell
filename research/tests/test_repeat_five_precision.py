import numpy as np
import pytest
import torch

from scripts.repeat_five_context import Context
from scripts.repeat_five_rank import RankNet
from scripts.repeat_five_shared import Shared, predict, solve
from scripts.repeat_five_precision import (Noise, weighted, estimate, train, combine, METHODS)
from scripts.repeat_percentile_projection import project


def test_free_intercepts_and_both_penalties():
    rng = np.random.default_rng(116)
    n,m,t,k = 4,6,13,5
    a,b = rng.normal(size=(2,n,m,t,k))
    y = rng.normal(size=(n,t,m))
    w = rng.lognormal(size=(n,t,m))
    measured = weighted(*(torch.tensor(v) for v in (a,b,y,w)))
    for j in range(m):
        design = np.zeros((n,t,k*(n+1)+n))
        design[:,:,:k] = a[:,j]
        for i in range(n):
            design[i,:,k*(i+1):k*(i+2)] = b[i,j]
            design[i,:,k*(n+1)+i] = 1.
        scale = np.sqrt(w[:,:,j]/w[:,:,j].mean(1,keepdims=True))
        x = (scale[:,:,None]*design).reshape(n*t,-1)
        full = np.vstack([x,np.eye(x.shape[1])[:-n]])
        labels = np.r_[(y[:,:,j]*scale).ravel(),np.zeros((n+1)*k)]
        solution = np.linalg.lstsq(full,labels,rcond=None)[0]
        np.testing.assert_allclose(measured[0][j],solution[:k],atol=2.e-13,rtol=0.)
        np.testing.assert_allclose(measured[1][:,j],solution[k:-n].reshape(n,k),atol=2.e-13,rtol=0.)
    with pytest.raises(ValueError):
        weighted(*(torch.tensor(v) for v in (a,b,y,-w)))


def test_unit_weight_limit():
    torch.manual_seed(399)
    a,b = torch.randn((2,3,6,11,7),dtype=torch.double)
    a -= a.mean(2,keepdim=True)
    b -= b.mean(2,keepdim=True)
    y = torch.randn((3,11,6),dtype=torch.double)
    for expected,actual in zip(solve(a,b,y),weighted(a,b,y,torch.ones_like(y)),strict=True):
        torch.testing.assert_close(expected,actual,atol=1.e-13,rtol=0.)


def test_query_order_label_blindness_and_original_predictions():
    torch.manual_seed(399)
    base = Shared(RankNet()).double().eval()
    source = Context(base).double().eval()
    net = Noise().double().eval()
    x = [torch.randint(0,7,(128+i,5)).double() for i in (27,39,20)]
    y = torch.randint(0,12,(3,128,6)).double()
    idx = torch.arange(127,-1,-1).repeat(3,1)
    with torch.inference_mode():
        baseline = predict(base,x,y)
        for layer in net.layers:
            if hasattr(layer,'weight'):
                layer.weight.normal_(0.,.1)
        forecasts,v = estimate(base,x,y,source,net,idx)
        altered,w = estimate(base,x,9*y.roll(1,1),source,net,idx)
        reversed_x = [torch.cat((p[:128],p[128:].flip(0))) for p in x]
        other,z = estimate(base,reversed_x,y,source,net,idx)
    assert any(not torch.equal(p,q) for p,q in zip(forecasts,altered,strict=True))
    for j,(p,r) in enumerate(zip(forecasts,other,strict=True)):
        torch.testing.assert_close(p[0],baseline[j],atol=1.e-13,rtol=0.)
        torch.testing.assert_close(p,r.flip(1),atol=1.e-12,rtol=0.)
        assert torch.equal(v[j],w[j]) and torch.all(v[j]>.002) and torch.all(v[j]<.25)
        torch.testing.assert_close(v[j][128:],z[j][128:].flip(0),atol=1.e-13,rtol=0.)


def test_seeded_training_and_frozen_representation():
    rng = np.random.default_rng(29)
    model = Shared(RankNet()).eval()
    x,y = rng.integers(0,12,(8,256,5)),rng.integers(0,10,(8,256,6))
    def run():
        return train(model,x,y,np.array(['one']*8),np.ones(8)/8,np.arange(8),39902,
                     steps=4,tail=2,every=1)
    states,trace = run()
    second,again = run()
    assert trace==again and len(trace)==4 and len(states)==1
    assert torch.count_nonzero(states[0]['layers.2.weight'])
    assert all(torch.equal(states[0][k],v) for k,v in second[0].items())
    assert all(p.grad is None for p in model.parameters())


def test_individual_controls_and_nominee():
    rng = np.random.default_rng(77)
    parent = project(rng.random((39,6)))
    x = rng.random((3,2,6,39,6))
    out = combine(parent,x)
    assert list(out)==list(METHODS) and len(out)==9
    p = np.stack([[project(z) for z in rows] for rows in x.mean(1)])
    d = p[:,1:]-p[:,[0]]
    expected = [project(parent+v) for v in [*d.mean(0)[1:4],*d[:,0],d[:,4].mean(0)]]
    expected.extend((p[:,1].mean(0),project(parent+d[:,0].mean(0))))
    for forecast,target in zip(out.values(),expected,strict=True):
        np.testing.assert_allclose(forecast,target,atol=1.e-14,rtol=0.)
