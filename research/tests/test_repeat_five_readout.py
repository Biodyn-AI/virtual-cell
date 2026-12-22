from copy import deepcopy

import numpy as np
import torch

from scripts.repeat_five_rank import RankNet
from scripts.repeat_five_shared import Shared, predict
from scripts.repeat_five_readout import (Response, features, influence, estimate,
                                        train, combine, METHODS)
from scripts.repeat_percentile_projection import project


def panels():
    torch.manual_seed(396)
    model = Shared(RankNet()).double().eval()
    x = [torch.randint(0,20,(128+i,5)).double() for i in [31,21,32]]
    y = torch.randint(0,15,(3,128,6)).double()
    return model,x,y


def test_zero_limit_unequal_queries_and_matched_rank_control():
    model,x,y = panels()
    net = Response().double()
    control = deepcopy(net)
    with torch.inference_mode():
        baseline = predict(model,x,y)
        forecasts,changes = estimate(model,x,y,net,control,torch.arange(128).repeat(3,1))
        assert torch.count_nonzero(changes)==0
        for p,q in zip(forecasts,baseline,strict=True):
            for r in p:
                torch.testing.assert_close(r,q,atol=2.e-13,rtol=0.)
    observed = torch.stack([p[:128] for p in x])
    error = torch.randn_like(y)
    a = features(observed,y,error)
    b = features(observed,(y+1)**2,error)
    assert a.shape==(3,128,46)
    torch.testing.assert_close(a[:,:,:34],b[:,:,:34],atol=0.,rtol=0.)
    assert not torch.equal(a,b)
    with torch.no_grad():
        net.layers[-1].weight.normal_()
    torch.testing.assert_close(net(a,False),net(b,False),atol=0.,rtol=0.)
    torch.testing.assert_close(net(a).mean(1),torch.zeros_like(y[:,0]),atol=1.e-14,rtol=0.)
    assert not torch.equal(net(a),net(b))


def test_reference_and_query_permutation():
    model,x,y = panels()
    net,control = Response().double(),Response().double()
    with torch.inference_mode():
        for branch in net,control:
            branch.layers[-1].weight.normal_()
        indexes = torch.arange(128).repeat(3,1)
        forecast,_ = estimate(model,x,y,net,control,indexes)
        reverse = [torch.cat((z[:128].flip(0),z[128:].flip(0))) for z in x]
        other,_ = estimate(model,reverse,y.flip(1),net,control,indexes)
    for left,right in zip(forecast,other,strict=True):
        assert len(left)==5
        torch.testing.assert_close(left,right.flip(1),atol=2.e-12,rtol=0.)


def test_same_system_as_direct_solve_for_adjusted_responses():
    torch.manual_seed(8)
    n,m,t,k = 3,6,12,4
    a,b = torch.randn((2,n,m,t,k),dtype=torch.double)
    u,v = torch.randn((2,n,m,15,k),dtype=torch.double)
    y = torch.randn((n,t,m),dtype=torch.double)
    expected = torch.zeros((n,15,m),dtype=torch.double)
    for j in range(m):
        x = torch.cat((a[:,j].reshape(n*t,k),torch.block_diag(*b[:,j])),1)
        z = torch.cat((u[:,j].reshape(n*15,k),torch.block_diag(*v[:,j])),1)
        design = torch.cat([x,torch.eye(x.shape[1],dtype=x.dtype)])
        target = torch.cat([y[:,:,j].ravel(),torch.zeros(x.shape[1],dtype=x.dtype)])
        expected[:,:,j] = (z@torch.linalg.lstsq(design,target).solution).reshape(n,15)
    actual = influence([a,b],[u,v],y)
    torch.testing.assert_close(actual,expected,atol=2.e-13,rtol=0.)


def test_repeatable_frozen_backbone_training():
    model,x,y = panels()
    model = model.float()
    old = deepcopy(model.state_dict())
    rng = np.random.default_rng(108)
    inputs = rng.integers(0,12,(8,256,5)),rng.integers(0,25,(8,256,6))
    def example():
        return train(model,*inputs,np.array(['one']*8),np.ones(8)/8,np.arange(8),39601,
                     steps=4,tail=2,every=1)
    first,trace = example()
    second,again = example()
    assert trace==again and len(trace)==4
    assert len(first)==2 and not torch.equal(first[0]['layers.4.weight'],first[1]['layers.4.weight'])
    for p,q in zip(first,second,strict=True):
        assert all(torch.equal(p[k],q[k]) for k in p)
    assert all(torch.equal(old[k],v) for k,v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())


def test_all_response_controls():
    rng = np.random.default_rng(67)
    parent = project(rng.random((55,6)))
    x = rng.random((3,2,5,55,6))
    out = combine(parent,x)
    assert list(out)==list(METHODS) and len(out)==9
    p = np.stack([[project(z) for z in rows] for rows in x.mean(1)])
    d = p[:,1:]-p[:,[0]]
    expected = [project(parent+v) for v in [*d.mean(0)[1:],*d[:,0]]]
    expected.extend((p[:,1].mean(0),p[:,0].mean(0),project(parent+d[:,0].mean(0))))
    for forecast,target in zip(out.values(),expected,strict=True):
        np.testing.assert_allclose(forecast,target,atol=1.e-14,rtol=0.)
