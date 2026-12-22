import numpy as np
import pytest
import torch

from scripts.repeat_five_categorical import predict,classify
from scripts.repeat_five_continuous import Extended,continuous
from scripts.repeat_five_cotrain import Cotrain,components,implied
from scripts.repeat_percentile_learning import ranks


def example():
    torch.manual_seed(42701)
    model=Cotrain().double()
    x=torch.randint(0,8,(2,146,5)).double()
    y=torch.randint(0,7,(2,128,6)).double()
    return model,x,y


def test_rebuild_451_and_midrank_identity():
    _,_,y=example()
    cut,_=classify(y,y)
    v=components(y,cut)
    torch.testing.assert_close(v,continuous(y))
    high=(y>cut[:,None]).double()
    observed=ranks(y)[0].double()
    torch.testing.assert_close((1+high-high.mean(1,keepdim=True)-v[:,:,:6])/2,observed)
    torch.testing.assert_close(v.mean(1),torch.zeros_like(v[:,0]))


def test_auxiliary_thresholds_are_external_to_queries():
    z=torch.arange(10.).view(1,10,1).expand(1,10,6)
    cut=torch.tensor([[0,1,2,3,4,5.]])
    out=components(z,cut)
    assert out.shape==(1,10,21)
    assert not torch.equal(out[:,:,0],out[:,:,5])
    torch.testing.assert_close(out.mean(1),torch.zeros_like(out[:,0]),atol=1.e-6,rtol=0.)


def test_raw_update_equals_prior_model():
    model,x,y=example()
    torch.manual_seed(42701)
    old=Extended().double()
    for k,v in old.state_dict().items():torch.testing.assert_close(v,model.state_dict()[k])
    with torch.no_grad():
        old.effect.normal_()
        model.effect.copy_(old.effect)
    model.mode='raw'
    new,gap=predict(model,list(x),y,2,check=True)
    torch.testing.assert_close(torch.stack(new),old(x,y,2))
    assert gap<1.e-10


def test_auxiliary_gradient_and_ragged_evaluation():
    model,x,y=example()
    logits,side=model(x,y,2)
    assert side.shape==(2,18,21) and logits.shape==(2,18,64)
    torch.testing.assert_close(side.mean(1),torch.zeros_like(side[:,0]))
    (logits.square().mean()+side.square().mean()).backward()
    for q in (model.effect,model.levels[0].weight,model.maps.weight):
        assert torch.isfinite(q.grad).all() and q.grad.norm()>0
    direct,gap=predict(model,[x[0],x[1,:131]],y,2,check=True)
    assert gap<1.e-10 and [len(t) for t in direct]==[18,3]


def test_projection_and_constant_marker():
    h=np.random.default_rng(42).random((12,6))
    v=np.zeros_like(h)
    np.testing.assert_allclose(implied(h,v),.5*(1.+h-h.mean(0)),atol=1.e-12)
    z=implied(h,np.arange(72).reshape(12,6)/5.)
    assert z.min()==0. and z.max()==1.
    np.testing.assert_allclose(z.mean(0),.5,atol=1.e-12)


def test_invalid_mode():
    model,x,y=example()
    model.mode='invalid'
    with pytest.raises(ValueError):
        model(x,y,2)
