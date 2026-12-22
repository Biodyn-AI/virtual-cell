import pytest
import torch

from scripts.repeat_five_continuous import Extended,shuffle_sides
from scripts.repeat_five_iterative import Iterative,forecast
from scripts.repeat_five_refine import Refine


def example():
    torch.manual_seed(42701)
    model=Refine().double()
    x=torch.randint(0,23,(4,256,5)).double()
    y=torch.randint(0,16,(4,128,6)).double()
    return model,x,y


def test_identical_start_to_binary_recalculation():
    model,x,y=example()
    torch.manual_seed(42701)
    original=Iterative().double()
    assert not torch.count_nonzero(model.effect)
    torch.testing.assert_close(original(x,y),model(x,y),rtol=0.,atol=0.)
    with torch.no_grad():model.effect.normal_(std=.05)
    assert not torch.equal(original(x,y),model(x,y))
    model.mode='off'
    torch.testing.assert_close(original(x,y),model(x,y),rtol=0.,atol=0.)


def test_one_step_and_shuffle():
    model,x,y=example()
    with torch.no_grad():model.effect.normal_(std=.07)
    earlier=Extended().double()
    earlier.load_state_dict({k:v for k,v in model.state_dict().items() if k!='damping'})
    torch.testing.assert_close(model(x,y,1),earlier(x,y,2),rtol=0.,atol=1.e-12)
    shifted=shuffle_sides(y,474)
    assert not torch.equal(model(x,shifted),model(x,y))
    model.mode='off'
    torch.testing.assert_close(model(x,shifted),model(x,y),rtol=0.,atol=0.)


def test_grouped_and_dense_agree():
    model,x,y=example()
    with torch.no_grad():model.effect.normal_(std=.04)
    for options in ({},{'local':False},{'shared':False},{'steps':1}):
        rows,gap=forecast(model,list(x),y,check=True,**options)
        assert gap<1.e-10 and len(rows)==4


def test_gradients_and_order():
    model,x,y=example()
    with torch.no_grad():model.effect.normal_(std=.06)
    q=model(x,y)
    assert q.shape==(4,128,64)
    r=torch.randperm(128)
    torch.testing.assert_close(q,model(torch.cat([x[:,r],x[:,128:]],1),y[:,r]))
    q.square().mean().backward()
    for par in model.parameters():
        assert par.grad is not None and par.grad.isfinite().all() and par.grad.norm()>0


def test_require_explicit_control():
    model,x,y=example()
    model.mode='bad'
    with pytest.raises(ValueError):model(x,y)
