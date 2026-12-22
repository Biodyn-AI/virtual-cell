import numpy as np
import pytest
import torch

from scripts.repeat_five_ordinal import bins,balance,Ordinal,estimate,criterion


def examples():
    torch.manual_seed(12)
    return torch.randint(0,15,(3,256,5)).double(),torch.randint(0,10,(3,128,6)).double()


def test_bin_overlap_with_ties():
    x,y=examples()
    y[0,:,0]=1.
    y[1,:,2]=torch.arange(128)
    p,r=bins(y)
    assert p.shape==(3,128,6,16)
    np.testing.assert_array_equal(p[0,:,0],1/16)
    np.testing.assert_allclose(p.mean(1),1/16,atol=2e-15,rtol=0.)
    np.testing.assert_allclose(p.sum(-1),1.,atol=2e-15,rtol=0.)
    np.testing.assert_array_equal(p[1,:,2].argmax(1),np.arange(128)//8)
    for k in range(10):
        row=y[2,k,3]
        left=int((y[2,:,3]<row).sum())
        end=int((y[2,:,3]<=row).sum())
        counts=np.bincount(np.arange(left,end)//8,minlength=16)
        np.testing.assert_allclose(p[2,k,3],counts/counts.sum(),rtol=0.,atol=2.e-15)
        assert r[2,k,3]==(left+end)/256


def test_balance_matches_iterative_log_updates():
    torch.manual_seed(98)
    z=torch.randn(2,31,6,16,dtype=torch.float64)*1.5
    p=balance(z)
    np.testing.assert_allclose(p.mean(1),1/16,atol=1.e-11,rtol=0.)
    np.testing.assert_allclose(p.sum(3),1.,atol=1.e-13,rtol=0.)
    for _ in range(100):
        z=z.log_softmax(3)
        z=z.log_softmax(1)
    np.testing.assert_allclose(p,z.softmax(3),atol=1.e-9,rtol=0.)


def test_cohort_predictions_and_order():
    x,y=examples()
    model=Ordinal().double()
    logits=model(x,y)
    assert logits.shape==(3,128,6,16)
    panels=[v for v in x]
    score,gap=estimate(model,panels,y,check=True)
    assert gap<1.e-11
    torch.testing.assert_close(torch.stack(score),logits,rtol=0.,atol=1.e-11)
    r=torch.randperm(128)
    q=128+torch.randperm(128)
    pred=model(x[:,torch.cat([r,q])],y[:,r])
    torch.testing.assert_close(logits[:,q-128],pred,rtol=0.,atol=1.e-11)
    order=torch.stack([r,r,r])
    permuted,_=estimate(model,panels,y,permutation=order)
    assert not torch.allclose(torch.stack(permuted),logits)


def test_complete_loss_and_gradients():
    x,y=examples()
    model=Ordinal().double()
    z=model(x,y)
    loss,rm,ce=criterion(z,y,.25)
    torch.testing.assert_close(loss,16*rm+.25*ce)
    torch.testing.assert_close(criterion(z,y,0.)[0],16*rm)
    loss.backward()
    for par in model.parameters():
        assert par.grad is not None and par.grad.isfinite().all() and par.grad.norm()>0


def test_unequal_lengths_and_invalid_shapes():
    x,y=examples()
    model=Ordinal().double()
    rows,gap=estimate(model,[x[0,:170],x[1,:204],x[2]],y,check=True)
    assert gap<1.e-11 and [len(a) for a in rows]==[42,76,128]
    with pytest.raises(ValueError):model(x,y[:,:126])
    with pytest.raises(ValueError):balance(x)
    with pytest.raises(ValueError):model(x[:,:128],y)
