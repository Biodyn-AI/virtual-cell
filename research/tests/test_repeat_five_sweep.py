import numpy as np
import pytest
import torch

from scripts.repeat_five_categorical import predict,classify
from scripts.repeat_five_continuous import Extended
from scripts.repeat_five_retune import forward as previous
from scripts.repeat_five_sweep import Sweep,cutoff,adapt
from scripts.repeat_surface_network import GRID


def sample():
    torch.manual_seed(491)
    model=Sweep().double()
    with torch.no_grad():model.effect.normal_(std=.03)
    x=torch.randint(0,23,(3,177,5)).double()
    y=torch.randint(0,91,(3,128,6)).double()
    return model,x,y


def test_seven_order_statistics_with_ties():
    _,x,y=sample()
    for n in (96,128):
        p=y[:,:n]
        for j in range(1,8):
            cut,code=cutoff(p,y,j)
            target=np.sort(p.numpy(),axis=1)[:,n*j//8-1]
            best=GRID[:-1][np.abs(target[:,:,None]-GRID[:-1]).argmin(-1)]
            np.testing.assert_array_equal(cut,best)
            np.testing.assert_array_equal(code,(y.numpy()>best[:,None])@(2**np.arange(6)))
    old=classify(y,y)
    for a,b in zip(old,cutoff(y,y,4)):
        assert torch.equal(a,b)


def test_same_median_scores_and_gradients():
    net,x,y=sample()
    old=Extended().double()
    old.load_state_dict(net.state_dict())
    for n in (128,96):
        a,b=net(x,y[:,:n],4),previous(old,x,y[:,:n])
        torch.testing.assert_close(a,b,rtol=0.,atol=2.e-12)
        for u,v in zip(torch.autograd.grad(a.square().mean(),tuple(net.parameters())),
                       torch.autograd.grad(b.square().mean(),tuple(old.parameters()))):
            torch.testing.assert_close(u,v,rtol=1.e-10,atol=1.e-11)
        if n==128:torch.testing.assert_close(a,old(x,y,2),rtol=0.,atol=2.e-12)


def test_full_solve_for_variable_length_panels():
    net,x,y=sample()
    for j in (1,4,7):
        output,error=predict(net,list(x),y,j,check=True)
        assert error<1.e-11
        torch.testing.assert_close(torch.stack(output),net(x,y,j),rtol=0.,atol=2.e-12)
        variable,other=predict(net,[x[0],x[1,:143],x[2,:169]],y,j,check=True)
        assert [len(z) for z in variable]==[49,15,41] and other<1.e-11


def test_inputs_are_paired_examples_only():
    net,x,y=sample()
    with pytest.raises(ValueError):net(x,y,8)
    with pytest.raises(ValueError):net(x,y[:,:97],2)
    with pytest.raises(ValueError):net(x[:,:128],y,6)
    with pytest.raises(ValueError):adapt(net,x.repeat(3,1,1),y.repeat(3,1,1),47001,2)


def test_reproducible_adaptation_draws():
    from scripts.repeat_five_retune import adapt as baseline
    net,x,y=sample()
    original={k:v.clone() for k,v in net.state_dict().items()}
    x=x[:,:128].repeat(3,1,1)
    y=y.repeat(3,1,1)
    state,trace=adapt(net,x,y,47001,8)
    again,proof=adapt(net,x,y,47001,8)
    _,old=baseline(net,x,y,47001,False,(8,))
    assert proof==trace and [r[0] for r in trace]==[r[0] for r in old]
    for k,v in net.state_dict().items():
        assert torch.equal(v,original[k]) and torch.equal(state[k],again[k])
    assert np.isfinite([r[1] for r in trace]).all()
    assert not torch.equal(state['effect'],net.effect.float())
