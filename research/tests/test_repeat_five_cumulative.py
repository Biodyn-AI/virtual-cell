import pytest
import torch

from scripts.repeat_five_cumulative import Cumulative,kernel,estimate,adapt
from scripts.repeat_five_ordinal import Ordinal,criterion
from scripts.repeat_five_rerank import forward


def sample(n=128,q=18):
    torch.manual_seed(195)
    return torch.randint(0,20,(3,n+q,5)).double(),torch.randint(0,10,(3,n,6)).double()


def test_kernel_as_all_threshold_errors():
    matrix=kernel()
    h=torch.triu(torch.ones(16,16,dtype=torch.float64))[:,:15]
    h=h-h.mean(0)
    torch.testing.assert_close(matrix,(h@h.T)/torch.linalg.matrix_norm(h,ord=2)**2)
    torch.testing.assert_close(matrix.sum(1),torch.zeros(16,dtype=torch.float64),atol=1.e-13,rtol=0.)
    assert matrix[0,1]>matrix[0,9] and matrix[2,2]>matrix[2,3]


@pytest.mark.parametrize('n',[96,128])
def test_first_plain_step_recovers_ordinal_regression(n):
    x,y=sample(n)
    torch.manual_seed(52)
    net=Cumulative(False).double()
    torch.manual_seed(52)
    old=Ordinal().double()
    torch.testing.assert_close(net(x,y,steps=1),forward(old,x,y),rtol=0.,atol=1.e-11)


def test_all_solves_and_variable_query_rows():
    x,y=sample()
    for smooth in (True,False):
        net=Cumulative(smooth).double()
        for steps in (1,3):
            logits,gap=estimate(net,list(x),y,steps=steps,check=True)
            assert gap<1.e-10
            torch.testing.assert_close(torch.stack(logits),net(x,y,steps=steps),rtol=0.,atol=1.e-11)
        logits,gap=estimate(net,[x[0],x[1,:131],x[2,:135]],y,check=True)
        assert [len(v) for v in logits]==[18,3,7] and gap<1.e-10


def test_equivariance_and_gradient():
    x,y=sample()
    net=Cumulative(True).double()
    output=net(x,y)
    loss=criterion(output,y[:,:18],.25)[0]
    loss.backward()
    for p in (net.log_gain,net.damping,net.gate):
        assert torch.isfinite(p.grad).all() and (p.grad.abs().sum(-1)>0).all()
    order=torch.randperm(128)
    query=torch.randperm(18)
    actual=net(x[:,torch.cat([order,128+query])],y[:,order])
    torch.testing.assert_close(actual,output[:,query],rtol=0.,atol=1.e-11)
    assert not torch.allclose(net(x,y,steps=1),output)


def test_adaptation_uses_only_paired_examples_and_matched_draws():
    x,y=sample()
    x=x[:,:128].repeat(3,1,1)
    y=y.repeat(3,1,1)
    seeds=[]
    for smooth in (True,False):
        net=Cumulative(smooth)
        before=net.head.weight.detach().clone()
        weights,trace=adapt(net,x,y,47001,steps=2)
        assert len(trace)==2 and not torch.equal(before,weights['head.weight'])
        assert torch.equal(net.head.weight,before)
        seeds.append([v[0] for v in trace])
    assert seeds[0]==seeds[1]
    with pytest.raises(ValueError):adapt(net,x[:,:127],y,47001,steps=2)
    with pytest.raises(ValueError):net(x,y)
    with pytest.raises(ValueError):net(x.float(),y[:,:96].float(),steps=4)
