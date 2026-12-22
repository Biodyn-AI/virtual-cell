import pytest
import torch

from scripts.repeat_five_iterative import Iterative
from scripts.repeat_five_latent import Latent, forecast, enumerate_hidden


def example():
    torch.manual_seed(38)
    return torch.randint(0,22,(3,256,5)).double(),torch.randint(0,12,(3,128,6)).double()


def test_zero_factor_recovers_trained_pair_model():
    x,y=example()
    torch.manual_seed(42702)
    model=Latent().double()
    torch.manual_seed(42702)
    older=Iterative().double()
    torch.testing.assert_close(model(x,y,mode='off'),older(x,y),rtol=0.,atol=2.e-12)
    assert (model(x,y)-older(x,y)).abs().max()>.00001


def test_hidden_product_against_enumeration():
    model=Latent().double()
    bias=torch.randn(11,3,dtype=torch.double)
    effect=model.effect(bias)
    torch.testing.assert_close(effect,enumerate_hidden(model,bias),atol=1.e-12,rtol=0.)
    assert effect.abs().max()>.0001
    assert (effect@model.basis[:,model.order<=2]).abs().max()<1.e-11
    assert effect.sum(1).abs().max()<1.e-11
    assert torch.isfinite(model.effect(bias*10000)).all()


def test_repeated_fits_match_dense_equations():
    x,y=example()
    model=Latent().double()
    people=[row[:n] for row,n in zip(x,[222,209,211])]
    for opts in ({},{'shared':False},{'local':False},{'mode':'off'},{'mode':'mean'},{'mode':'rotated'}):
        rows,gap=forecast(model,people,y,check=True,**opts)
        assert gap<1.e-10 and [len(a) for a in rows]==[94,81,83]
        assert all(torch.isfinite(a).all() for a in rows)
    torch.testing.assert_close(torch.stack(forecast(model,list(x),y)[0]),model(x,y))
    with pytest.raises(ValueError):
        model(x,y,mode='undefined')


def test_regions_are_separate():
    model=Latent().double()
    biases=torch.randn(2,144,3,dtype=torch.double)
    rotated=model.control(biases,'rotated')
    torch.testing.assert_close(rotated[:,0],biases[:,127])
    torch.testing.assert_close(rotated[:,128],biases[:,-1])
    torch.testing.assert_close(model.control(biases,'mean')[:,-1],biases[:,:128].mean(1))


def test_permutations_and_no_update():
    x,y=example()
    model=Latent().double()
    reference=torch.randperm(128)
    query=128+torch.randperm(128)
    people=[1,2,0]
    changed=model(x[people][:,torch.cat([reference,query])],y[people][:,reference])
    torch.testing.assert_close(changed,model(x,y)[people][:,query-128])
    unadjusted=forecast(model,list(x),y,local=False,shared=False)[0]
    prior=forecast(model,list(x),y,steps=0)[0]
    torch.testing.assert_close(torch.stack(prior),torch.stack(unadjusted))


def test_initialization_and_gradients():
    x,y=example()
    model=Latent().double()
    assert model.damping.shape==(2,21) and not torch.count_nonzero(model.damping)
    model(x,y).square().mean().backward()
    for par in model.parameters():
        assert par.grad is not None and par.grad.isfinite().all() and par.grad.norm()>0
    assert (model.damping.grad.norm(dim=1)>0).all()
