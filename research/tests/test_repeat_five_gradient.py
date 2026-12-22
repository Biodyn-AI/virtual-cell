"""Cross-check a covariance-weighted residual with exact differentiation."""
import torch
import pytest

from scripts.repeat_five_gradient import Gradient, correction, forecast
from scripts.repeat_five_refine import Refine
from scripts.repeat_five_iterative import forecast as previous
from scripts.repeat_five_readapt import forward,adapt


def sample():
    torch.manual_seed(42701)
    model=Gradient().double()
    x=torch.randint(0,23,(4,192,5)).double()
    y=torch.randint(0,25,(4,128,6)).double()
    return model,x,y


def test_initial_loss_and_gradient():
    net,x,y=sample()
    torch.manual_seed(42701)
    original=Refine().double()
    a,b=net(x,y),original(x,y)
    torch.testing.assert_close(a,b,rtol=0.,atol=0.)
    a.square().mean().backward()
    b.square().mean().backward()
    for name,p in original.named_parameters():
        torch.testing.assert_close(p.grad,net.get_parameter(name).grad,rtol=0.,atol=1.e-12)
    assert torch.all(net.adjust.grad.abs().sum(1)>0)


def test_covariance_and_gradient():
    net,_,_=sample()
    s=net.basis[:,net.order<=2]
    theta=torch.randn(11,21,dtype=torch.float64,requires_grad=True)
    truth=torch.randn_like(theta)
    p=(theta@s.T).softmax(-1)
    r=truth-p@s
    grad=torch.autograd.grad(-.5*r.square().sum(),theta)[0]
    c=correction(p,s,r)
    torch.testing.assert_close(c,grad,atol=1.e-12,rtol=0.)
    for j in range(len(p)):
        centered=s-p[j]@s
        cov=centered.T@torch.diag(p[j])@centered
        torch.testing.assert_close(c[j],cov@r[j],atol=1.e-12,rtol=0.)


def test_disabled_and_variable_queries():
    net,x,y=sample()
    with torch.no_grad():net.adjust.normal_(std=.5)
    original=Refine().double()
    original.load_state_dict({k:v for k,v in net.state_dict().items() if k!='adjust'})
    panels=[u[:176+j] for j,u in enumerate(x)]
    expected,_=previous(original,panels,y,check=True)
    for mode in ('all','off','diagonal','first'):
        output,gap=forecast(net,panels,y,variant=mode,check=True)
        assert gap<1.e-10
        assert net.variant=='all'
        if mode=='off':
            for a,b in zip(output,expected):torch.testing.assert_close(a,b,atol=1.e-12,rtol=0.)
        else:
            assert not torch.equal(output[0],expected[0])


def test_support_length_and_differentiation():
    net,x,y=sample()
    with torch.no_grad():
        net.adjust.normal_(std=.2)
        net.effect.normal_(std=.02)
    torch.testing.assert_close(forward(net,x,y),net(x,y),atol=1.e-12,rtol=0.)
    a=forward(net,x[:,:128],y[:,:96])
    assert a.shape==(4,32,64)
    assert torch.isfinite(torch.autograd.grad(a.square().mean(),net.adjust)[0]).all()


def test_reproducible_adaptation_and_guards():
    net,x,y=sample()
    with pytest.raises(ValueError):forecast(net,list(x),y,variant='arbitrary')
    args=net,x[:,:128].repeat(2,1,1),y.repeat(2,1,1),47001,False,(2,)
    a,one=adapt(*args)
    b,two=adapt(*args)
    assert one==two and torch.equal(a[2]['adjust'],b[2]['adjust'])
    assert a[2]['adjust'].abs().sum()>0 and net.adjust.abs().sum()==0
