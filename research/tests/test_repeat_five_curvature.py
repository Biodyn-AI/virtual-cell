import pytest
import torch

from scripts.repeat_five_categorical import Conditional, classify
from scripts.repeat_five_curvature import Curvature, eliminate, forecast, reference_statistics


def inputs():
    rng = torch.Generator().manual_seed(7)
    x = torch.randint(0,20,(3,148,5),generator=rng).double()
    y = torch.randint(0,21,(3,128,6),generator=rng).double()
    return x,y


def test_block_elimination_matches_dense_system():
    rnd = torch.Generator().manual_seed(427)
    a,b = torch.randn(2,3,7,4,dtype=torch.double,generator=rnd)
    v,r = torch.rand(2,3,7,6,dtype=torch.double,generator=rnd)
    v[1,:,0] = 0.
    common,private = eliminate(a,b,r,v)
    design = torch.cat([a.flatten(0,1),torch.block_diag(*b)],1)
    theta = torch.cat([common,private.flatten(0,1)])
    for k in range(6):
        system = design.T@(v[:,:,k].reshape(-1,1)*design)+torch.eye(16)
        rhs = design.T@r[:,:,k].flatten()
        torch.testing.assert_close(theta[:,k],torch.linalg.solve(system,rhs),atol=2.e-12,rtol=0.)


def test_second_derivative_is_the_variance():
    x,y = inputs()
    model = Curvature().double()
    *_,r,_,variance = reference_statistics(model,x,y)
    # Rebuild the 21 moments from an independent evaluation of the initial logits.
    prefix = {}
    handle = model.head.register_forward_hook(lambda m,a,v:prefix.update(head=v.detach()))
    model.design(x,y,2)
    handle.remove()
    _,labels = classify(y,y)
    signs = model.basis[labels]
    offset = torch.atanh(signs.sum(1,keepdim=True)/130.)*(model.order==1)
    coef = (prefix['head'][:,:128]*model.scale+offset)*(model.order<=2)
    logits = coef@model.basis.T
    subset = model.basis[:,model.order<=2]
    mean = logits.softmax(-1)@subset
    torch.testing.assert_close(signs[:,:,model.order<=2]-mean,r,atol=2.e-12,rtol=0.)
    h = .0002
    for k in (0,4,19):
        def normalizer(t):
            return torch.logsumexp(logits+t*subset[:,k],2)
        finite = (normalizer(h)+normalizer(-h)-2*normalizer(0.))/(h*h)
        torch.testing.assert_close(finite,variance[:,:,k],rtol=0.,atol=2.e-7)


def test_unit_variances_restore_original_pair_network():
    x,y = inputs()
    old = Conditional().double()
    model = Curvature().double()
    model.load_state_dict(old.state_dict())
    torch.testing.assert_close(model(x,y,2,mode='unit'),old(x,y,2),atol=2.e-12,rtol=0.)
    assert (model(x,y,2)-old(x,y,2)).abs().max()>.0001


def test_prediction_without_padding_and_finite_training_gradient():
    x,y = inputs()
    model = Curvature().double()
    estimated = model(x,y,2)
    out,gap = forecast(model,list(x),y,check=True)
    assert gap<1.e-10
    torch.testing.assert_close(estimated,torch.stack(out),rtol=0.,atol=2.e-12)
    out,_ = forecast(model,[x[0],x[1,:130],x[2,:131]],y)
    assert [len(row) for row in out]==[20,2,3]
    estimated.square().mean().backward()
    assert model.maps.weight.grad.norm()>0
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters())


def test_modes_and_invalid_permutations():
    x,y = inputs()
    model = Curvature().double()
    with pytest.raises(ValueError):
        model(x,y,1)
    with pytest.raises(ValueError):
        forecast(model,list(x),y,mode='wrong')
    with pytest.raises(ValueError):
        forecast(model,list(x),y,mode='rotated',permutation=torch.zeros((3,128),dtype=torch.long))
    for mode in ('mean','unit','off','shared','personal'):
        out,_ = forecast(model,list(x),y,mode=mode)
        assert torch.isfinite(torch.cat(out)).all()


def test_reference_order_and_identity_permutation():
    x,y = inputs()
    model = Curvature().double()
    expected = model(x,y,2)
    order = torch.randperm(128)
    same = torch.cat([x[:,order],x[:,128:]],1)
    torch.testing.assert_close(model(same,y[:,order],2),expected,atol=2.e-12,rtol=0.)
    perm = torch.arange(128)[None].repeat(3,1)
    out,_ = forecast(model,list(x),y,mode='rotated',permutation=perm)
    torch.testing.assert_close(torch.stack(out),expected,atol=2.e-12,rtol=0.)
