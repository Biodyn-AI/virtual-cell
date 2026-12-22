import numpy as np
import pytest
import torch

from scripts.repeat_five_cdf import base_cdf,integral
from scripts.repeat_five_grid import cdf,criterion,overlap_check,adapt
from scripts.repeat_five_cumulative import Cumulative
from scripts.repeat_five_ordinal import balance
from scripts.repeat_surface_network import GRID


def sample(n=96):
    rng=torch.Generator().manual_seed(516)
    reference=torch.randint(18,(2,n,6),generator=rng).double()
    reference[:,0,:]=8192
    logits=torch.randn(2,7,6,16,generator=rng,dtype=torch.double)
    return reference,logits


def test_direct_thresholds_and_overlap():
    ref,z=sample()
    p=z.softmax(-1)
    actual=cdf(p,ref)
    for i,r in enumerate(ref.numpy()):
        predicted=np.stack([integral(p[i,:,j].numpy(),base_cdf(r)[j]) for j in range(6)],axis=1)
        np.testing.assert_allclose(actual[i],predicted,rtol=0.,atol=2.e-15)
        assert overlap_check(p[i].numpy(),r,actual[i].numpy())<1.e-12
        bad=actual[i].numpy().copy()
        bad[0,2,20]+=.01
        with pytest.raises(ArithmeticError):
            overlap_check(p[i].numpy(),r,bad)


def test_tied_and_constant_reference_marker():
    ref,z=sample(128)
    ref[:,:,3]=0.
    ref[:,:,4]=4000.
    ref[:,:,5]=12.
    p=cdf(z.softmax(-1),ref)
    assert p.min()>=0 and p.max()<=1+1.e-14
    assert (p.diff(dim=-1)>=-1.e-14).all()
    assert p[:,:,3,0].min()>.95 and p[:,:,4,-1].max()<.05
    assert p[:,:,5,11].max()<.05 and p[:,:,5,12].min()>.95


def test_balancing_imposes_empirical_marginal():
    ref,z=sample()
    got=cdf(balance(z),ref).mean(dim=1)
    for row,r in zip(got,ref):
        np.testing.assert_allclose(row,base_cdf(r.numpy()),atol=2.e-10,rtol=0.)
    assert (got-cdf(z.softmax(-1),ref).mean(1)).abs().max()>.01


def test_marker_order_and_bad_shapes():
    ref,z=sample()
    p=z.softmax(-1)
    order=[3,5,0,1,4,2]
    torch.testing.assert_close(cdf(p[:,:,order],ref[:,:,order]),cdf(p,ref)[:,:,order])
    for bad in [ref[:,:,:5],ref[:,1:],ref[:1],-ref]:
        with pytest.raises(ValueError):
            cdf(p,bad)


def test_gradient_matches_directional_difference_and_score():
    ref,z=sample()
    z.requires_grad_()
    counts=ref[:,:7].clone()
    loss=criterion(z,ref,counts)
    c=cdf(z.softmax(-1),ref)
    truth=counts.unsqueeze(-1)<=torch.tensor(GRID[:-1])
    widths=torch.tensor(np.diff(np.log1p(GRID)))
    manual=((c-truth.double()).square()*widths).sum(-1).mean()
    torch.testing.assert_close(loss,manual,atol=1.e-12,rtol=0.)
    g,=torch.autograd.grad(loss,z)
    direction=torch.cos(torch.arange(g.numel()).reshape_as(g).double())
    lo=criterion(z-1.e-5*direction,ref,counts)
    hi=criterion(z+1.e-5*direction,ref,counts)
    torch.testing.assert_close((hi-lo)/2.e-5,(g*direction).sum(),atol=1.e-9,rtol=0.)


def test_update_reproducible_with_paired_examples_only():
    torch.manual_seed(516)
    x=torch.randint(16,(8,128,5)).float()
    y=torch.randint(12,(8,128,6)).float()
    net=Cumulative()
    first,t1=adapt(net,x,y,47001,steps=2)
    second,t2=adapt(net,x,y,47001,steps=2)
    assert t1==t2 and np.isfinite(t1[0][1])
    assert not torch.equal(first['head.weight'],net.head.weight)
    for name in first:
        assert torch.equal(first[name],second[name])
