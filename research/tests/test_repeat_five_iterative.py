import pytest
import torch

from scripts.repeat_five_categorical import Conditional
from scripts.repeat_five_iterative import Iterative,forecast


def example():
    torch.manual_seed(38)
    return torch.randint(0,22,(3,256,5)).double(),torch.randint(0,12,(3,128,6)).double()


def test_first_step_is_paired_network():
    x,y=example()
    torch.manual_seed(42702)
    model=Iterative().double()
    torch.manual_seed(42702)
    older=Conditional().double()
    logits=model(x,y,steps=1)
    torch.testing.assert_close(logits,older(x,y,2),rtol=0.,atol=2.e-12)
    assert (model(x,y)-logits).abs().max()>.00001


def test_repeated_fits_match_dense_equations():
    x,y=example()
    model=Iterative().double()
    people=[row[:n] for row,n in zip(x,[222,209,211])]
    for opts in ({},{'shared':False},{'local':False},{'fixed':True}):
        rows,gap=forecast(model,people,y,check=True,**opts)
        assert gap<1.e-10 and [len(a) for a in rows]==[94,81,83]
        assert all(torch.isfinite(a).all() for a in rows)
    first,second=(forecast(model,list(x),y,steps=i)[0] for i in [2,3])
    torch.testing.assert_close(torch.stack(second),model(x,y))
    assert not torch.allclose(torch.stack(first),torch.stack(second))


def test_permutations_and_no_update():
    x,y=example()
    model=Iterative().double()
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
    model=Iterative().double()
    assert model.damping.shape==(2,21) and not torch.count_nonzero(model.damping)
    model(x,y).square().mean().backward()
    for par in model.parameters():
        assert par.grad is not None and par.grad.isfinite().all() and par.grad.norm()>0
    assert (model.damping.grad.norm(dim=1)>0).all()


def test_require_three_or_fewer_steps():
    x,y=example()
    model=Iterative().double()
    for n in [-1,4]:
        with pytest.raises(ValueError):model(x,y,steps=n)
    with pytest.raises(ValueError):model(x[:,:128],y)
