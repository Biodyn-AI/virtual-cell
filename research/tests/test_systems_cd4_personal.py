import numpy as np
import pytest
import torch

from scripts import systems_cd4_personal as m


def test_primal_equals_direct_dual_and_differentiates():
    x = torch.randn(3,8,7,dtype=torch.float64,requires_grad=True)
    q = torch.randn(3,5,7,dtype=torch.float64)
    e = torch.randn(3,8,1,dtype=torch.float64)
    z = x-x.mean(1,keepdim=True)
    direct = (q-x.mean(1,keepdim=True))@z.mT@torch.linalg.solve(z@z.mT+2.*torch.eye(8),e)
    fit = m.solve(x,q,e)
    torch.testing.assert_close(fit,direct)
    f = lambda v:m.solve(v,q,e)
    assert torch.autograd.gradcheck(f,(x,))


def test_order_equivariant_and_reference_labels_matter():
    torch.manual_seed(156)
    model = m.Personal().double()
    x = torch.randn(2,12,24,dtype=torch.float64)
    q = torch.randn(2,23,24,dtype=torch.float64)
    y = torch.rand(2,12,1,dtype=torch.float64)
    outputs = model(x,q,y)
    assert outputs.shape==(2,23,3)
    torch.testing.assert_close(outputs.mean(1),torch.full_like(outputs[:,0],.5))
    a,b = torch.randperm(12),torch.randperm(23)
    torch.testing.assert_close(outputs[:,b],model(x[:,a],q[:,b],y[:,a]))
    displaced = model(x,q,y[:,a])
    assert (displaced[:,:,2]-outputs[:,:,2]).abs().max()>.0001
    torch.testing.assert_close(displaced[:,:,0],outputs[:,:,0])
    outputs.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_held_training_rejected_before_fetching_any_answer():
    train,test = m.previous.split(1)
    with pytest.raises(ValueError):
        m.sources(train+[test[0]],test)
    with pytest.raises(ValueError):
        m.sources(train[:-1],test)


def test_sampling_is_disjoint_and_midrank_correct():
    rng = np.random.default_rng(16)
    x = np.arange(302)
    cohort = [(np.broadcast_to(x[:,None],(302,24)),x//4)]
    a,q,y,t = m.episode(rng,cohort)
    assert len(a)==128 and len(q)==96 and not np.intersect1d(a[:,0],q[:,0]).size
    np.testing.assert_equal(y,m.inputs.ranks(a[:,0]//4))
    np.testing.assert_equal(t,m.inputs.ranks(q[:,0]//4))


def test_visible_features_are_invariant_to_order():
    raw = np.random.default_rng(116).integers(0,40,size=(500,6))
    raw[:,1] = 0
    z = m.features(raw)
    assert z.shape==(500,24) and np.isfinite(z).all()
    np.testing.assert_allclose(z,m.features(raw[::-1])[::-1],rtol=0.,atol=1.e-6)
