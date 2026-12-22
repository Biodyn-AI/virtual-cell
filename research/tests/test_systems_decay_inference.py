"""Biological grouping, missing loci and held-chromosome isolation."""
import numpy as np
import pytest
import torch

from vhcell import systems_decay_inference as model


def sample(n=100):
    rng = np.random.default_rng(740)
    core = rng.uniform(.1,10,(n,16))
    context = rng.integers(0,20,(n,19)).astype(float)
    codons = rng.integers(0,10,(n,3,64)).astype(float)
    pairs = rng.integers(0,10,(n,5,16)).astype(float)
    for x in core,context,codons,pairs:
        x[7] = np.nan
    mask = np.arange(n)%4==0
    y = rng.normal(7,1,(n,4))
    y[mask] = np.nan
    y[::3,0] = np.nan
    return core,context,codons,pairs,mask,y


def test_preprocessing_excludes_test_and_skipped_information():
    core,context,codons,pairs,mask,y = sample()
    x = model.design(core,context,codons,pairs,~mask)
    assert np.isfinite(x.matrix).all()
    assert x.matrix.shape==(100,2*(16+19+192+85))
    core[mask] = 1000.
    z = model.design(core,context,codons,pairs,~mask)
    np.testing.assert_equal(x.matrix[~mask],z.matrix[~mask])
    context[:,11:] += 30.
    changed = model.design(core,context,codons,pairs,~mask)
    for i,(l,r) in enumerate(zip(z.inputs('no_runs'),changed.inputs('no_runs'),strict=True)):
        np.testing.assert_equal(l,r)
    assert not np.array_equal(z.inputs('routes')[-1],changed.inputs('routes')[-1])
    assert sum(a.shape[1] for a in x.inputs('routes'))==x.matrix.shape[1]
    with pytest.raises(ValueError):
        model.design(core,context,codons[:3],pairs,~mask)


def test_rate_addition_is_distinct_from_log_addition():
    scores = torch.tensor([[[0.,1.,2.],[2.,1.,0.]]])
    weights = torch.zeros((2,3))
    common = torch.tensor([[2.,3.]])
    z,w = model.combine(common,scores,weights,'routes')
    np.testing.assert_allclose(z.numpy(),common.numpy()-np.log2(7./3.),atol=2.e-7)
    np.testing.assert_allclose(w.sum(2).numpy(),1.,atol=2.e-7)
    z,_ = model.combine(common,scores,weights,'linear')
    np.testing.assert_allclose(z.numpy(),[[1.,2.]])
    z,w = model.combine(common,scores,weights,'no_trailer')
    np.testing.assert_equal(w[:,:,2].numpy(),0.)
    np.testing.assert_allclose(z.numpy(),common.numpy()-np.log2([[1.5,3.]]),atol=2.e-7)
    z,_ = model.combine(common,scores+1,weights,'routes')
    np.testing.assert_allclose(z.numpy(),common.numpy()-np.log2(7./3.)-1,atol=3.e-7)


def test_tiny_training_and_illegal_labels():
    torch.set_num_threads(1)
    *raw,mask,y = sample()
    x = model.design(*raw,~mask)
    settings = dict(epochs=2,seeds=(740,),batch=32)
    a,stock = model.regional(x,mask,y,'routes',**settings)
    b,second = model.regional(x,mask,y,'routes',**settings)
    assert a.shape==(25,4) and stock.shape==(25,4,3)
    np.testing.assert_equal(a,b)
    np.testing.assert_equal(second,stock)
    np.testing.assert_allclose(stock.sum(2),1.,atol=1.e-6)
    for key in model.NEURAL:
        q,_ = model.regional(x,mask,y,key,**settings)
        assert np.isfinite(q).all() and q.shape==a.shape
    y[0,2] = 10.
    with pytest.raises(ValueError):
        model.regional(x,mask,y,'routes',**settings)


def test_controls_return_finite_held_gene_predictions():
    *raw,mask,y = sample()
    x = model.design(*raw,~mask)
    results = model.conventional(x,mask,y,trees=2,fourier=12)
    assert list(results)==list(model.CONTROLS)
    for q in results.values():
        assert q.shape==(25,4) and np.isfinite(q).all()
    np.testing.assert_allclose(results['median'][0],np.nanmedian(y,0))
    np.testing.assert_allclose(results['fixed'],np.log2(240.))
    y[~mask,3] = np.nan
    with pytest.raises(ValueError):
        model.conventional(x,mask,y,trees=2,fourier=12)
