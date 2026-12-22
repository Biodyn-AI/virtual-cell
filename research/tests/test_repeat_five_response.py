import pytest
import torch

from scripts.repeat_five_categorical import Conditional
from scripts.repeat_five_response import Response,forecast


def example():
    torch.manual_seed(42701)
    model=Response().double()
    x=torch.randint(8,(2,143,5)).double()
    y=torch.randint(8,(2,128,6)).double()
    return model,x,y


def test_initial_response_matches_the_paired_network():
    model,x,y=example()
    torch.manual_seed(42701)
    earlier=Conditional().double()
    torch.testing.assert_close(model(x,y,2),earlier(x,y,2),rtol=0.,atol=2.e-13)


def test_no_error_no_feedback():
    model,x,_=example()
    with torch.no_grad():
        model.out.weight.normal_()
    prior=torch.randn(2,15,21,dtype=x.dtype)
    for mode in ('diagonal','linear','constant','all'):
        assert torch.equal(prior,model.adjust(prior,torch.zeros_like(prior),mode))


def test_controls_isolate_coordinate_transmission_and_context():
    model,_,_=example()
    z=torch.zeros(1,21,dtype=torch.float64)
    z[0,2]=.75
    with torch.no_grad():
        model.mixing[2,9]=2.
        model.out.weight.normal_()
    prior=torch.randn_like(z)
    linear=model.adjust(prior,z,'linear')
    diagonal=model.adjust(prior,z,'diagonal')
    assert (linear-diagonal)[0,9].item()==pytest.approx(1.5)
    assert not torch.allclose(model.adjust(prior,z,'all'),model.adjust(prior,z,'constant'))
    zero=prior*0.
    torch.testing.assert_close(model.adjust(zero,z,'constant'),model.adjust(zero,z,'all'))


def test_joint_solve_and_unequal_queries():
    model,x,y=example()
    with torch.no_grad():
        model.out.weight.normal_()
    logits,gap=forecast(model,list(x),y,check=True)
    torch.testing.assert_close(torch.stack(logits),model(x,y,2))
    assert gap<1.e-10
    for mode in ('off','personal','shared','all'):
        logits,gap=forecast(model,[x[0],x[1,:131]],y,mode=mode,check=True)
        assert [len(r) for r in logits]==[15,3] and gap<1.e-10


def test_new_parameters_receive_gradients():
    model,x,y=example()
    for _ in range(2):
        model(x,y,2).square().mean().backward()
        with torch.no_grad():
            for param in model.parameters():
                if param.grad is not None:param.add_(param.grad,alpha=-.001)
    for param in (model.mixing,model.out.weight,model.context.weight,model.signal.weight):
        assert torch.isfinite(param.grad).all() and param.grad.norm()>0


def test_invalid_controls():
    model,x,y=example()
    with pytest.raises(ValueError):
        model(x,y,1)
    with pytest.raises(ValueError):
        forecast(model,list(x),y,mode='bad')
