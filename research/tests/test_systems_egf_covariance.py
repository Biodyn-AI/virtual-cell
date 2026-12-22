import numpy as np
import pytest
import torch

from vhcell import systems_egf_covariance as cov


def test_linear_and_interaction_kernels_are_psd_and_missing_profiles_finite():
    rng = np.random.default_rng(864)
    views = [rng.random((72,n)) for n in (33,18,24)]
    views[0][31:] = np.nan
    train = np.arange(72)<52
    blocks,context = cov.reference(views,train,0)
    assert np.isfinite(context).all()
    for mode in cov.KERNELS:
        k = cov.kernel(blocks,mode,np.arange(72),np.arange(72))
        assert np.isfinite(k).all()
        np.testing.assert_allclose(k,k.T,atol=2.e-6)
        assert np.linalg.eigvalsh(k).min()>-1.e-5
        copy = [v.copy() for v in views]
        copy[2][~train] *= 30
        new,static = cov.reference(copy,train,0)
        np.testing.assert_allclose(cov.kernel(new,mode,np.arange(52),np.arange(52)),k[:52,:52],atol=2.e-6)
        np.testing.assert_equal(static[train],context[train])


def test_inducing_basis_matches_direct_ridge_with_all_landmarks():
    rng = np.random.default_rng(42)
    views = [rng.random((28,d)) for d in (11,9,13)]
    train = np.arange(28)<20
    blocks,_ = cov.reference(views,train,1)
    ids = np.flatnonzero(train)
    z = cov.factor(blocks,'interaction',ids,ridge=1.e-5)
    gram = cov.kernel(blocks,'interaction',np.arange(28),ids)
    y = rng.normal(size=(20,2))
    direct = gram@np.linalg.solve(gram[train]+.8*np.eye(20),y)
    estimate = cov.ridge(z,ids,y,.8)
    np.testing.assert_allclose(estimate,direct,atol=4.e-5)


def test_independent_response_masks_clipped_and_reproducible():
    rng = np.random.default_rng(42)
    train = np.arange(64)<48
    views = [rng.random((64,d)) for d in (11,19,23)]
    blocks,_ = cov.reference(views,train,1)
    y = rng.normal(0,.01,(64,3))
    y[~train] = np.nan
    y[:9,2] = np.nan
    a = cov.estimate(blocks,train,y,count=21)
    assert a.shape==(len(cov.BASE),16,3) and np.isfinite(a).all()
    y[0,1] = .014
    b = cov.estimate(blocks,train,y,count=21)
    np.testing.assert_equal(a[:,:,[0,2]],b[:,:,[0,2]])
    y[-1,0] = 0.
    with pytest.raises(ValueError):
        cov.estimate(blocks,train,y,count=21)


def test_meta_learner_gets_no_excluded_label_or_scaling_input():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    p = rng.normal(0,.02,(128,9+len(cov.BASE),3))
    bio = rng.normal(size=(128,9))
    train = np.arange(128)<112
    y = .4*p[:112,1,1]+.6*p[:112,9,1]
    out = cov.combine(p,bio,train,y,1,seeds=(3,),epochs=3)
    assert out.shape==(len(cov.STACKS),16) and np.isfinite(out).all()
    p[-1] += .4
    bio[-1] += 5
    after = cov.combine(p,bio,train,y,1,seeds=(3,),epochs=3)
    np.testing.assert_allclose(out[:,:-1],after[:,:-1],atol=1.e-6)
    with pytest.raises(ValueError):
        cov.combine(p,bio,train,np.r_[y,0],1,seeds=(3,),epochs=3)


def test_without_covariance_uses_no_predictions_in_that_block():
    rng = np.random.default_rng(42)
    p = rng.normal(0,.02,(144,9+len(cov.BASE),3))
    bio = rng.normal(size=(144,12))
    train = np.arange(144)<120
    x = cov.design(p,bio,train,1,'original')
    p[:,9:] *= -5
    np.testing.assert_equal(x,cov.design(p,bio,train,1,'original'))


def test_additive_spacings_constrain_quantile_order_and_gradients():
    logits = torch.zeros(3,5,requires_grad=True)
    truth = torch.tensor([1.,0.,-1.])
    loss = cov.quantile_loss(logits,truth,True)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0,0]<0 and logits.grad[2,0]>0
    assert cov.quantile_loss(logits,truth,False)<loss


def test_paired_assembly_never_enters_hidden_outer_rows():
    from scripts import systems_egf_covariance as issue
    fold = np.arange(24)%4
    parts,labels = {},{}
    for k in (1,2,3):
        ids = np.flatnonzero((fold==0)|(fold==k))
        p = np.full((len(cov.BASE)+9,len(ids),3),k,dtype=float)
        p[:,fold[ids]==0] = 77.
        parts['0'+str(k)] = dict(pred=p,ids=ids)
        eligible = np.flatnonzero(fold==k)[:-1]
        labels[k] = dict(test=eligible,y=np.full(len(eligible),k/10))
    positions,values,y = issue.calibration(fold,0,parts,labels)
    assert (fold[positions]!=0).all() and values.shape==(15,15,3) and np.max(values)==3
    np.testing.assert_equal(y,fold[positions]/10)
    labels[3]['test'][-1] = 0
    with pytest.raises(ValueError):
        issue.calibration(fold,0,parts,labels)
