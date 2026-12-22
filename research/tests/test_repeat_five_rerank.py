import numpy as np
import pytest
import torch

from scripts.repeat_five_ordinal import Ordinal,bins
from scripts.repeat_five_rerank import forward,step,adapt,objective


def examples():
    torch.manual_seed(55)
    net=Ordinal().double()
    x=torch.randint(0,7,(3,151,5)).double()
    y=torch.randint(0,8,(3,128,6)).double()
    return net,x,y


def test_recover_original_and_gradients():
    net,x,y=examples()
    ref=net(x,y)
    received=forward(net,x,y)
    torch.testing.assert_close(received,ref,rtol=0.,atol=2.e-12)
    target=y[:,:23]
    def gradient(logits):
        criterion=objective(logits,target)
        return torch.autograd.grad(criterion,tuple(net.parameters()))
    for a,b in zip(gradient(ref),gradient(received)):
        torch.testing.assert_close(a,b,rtol=1.e-10,atol=1.e-11)


def test_targets_cannot_change_predictions():
    model,x,y=examples()
    changed=y.clone()
    changed[:,96:]=1000.
    a,b=step(model,x[:,:128],y,False)
    c,d=step(model,x[:,:128],changed,False)
    assert torch.equal(a,c) and not torch.equal(b,d)
    e,f=step(model,x[:,:128],y,True)
    assert torch.equal(a,e) and torch.equal(f,b.roll(1,1))


def test_order_equivariance():
    model,x,y=examples()
    before=forward(model,x[:,:128],y[:,:96])
    r=torch.randperm(96)
    q=96+torch.randperm(32)
    order=[2,0,1]
    later=forward(model,x[order][:,torch.cat([r,q])],y[order][:,r])
    torch.testing.assert_close(before[order][:,q-96],later,rtol=0.,atol=2.e-12)


def test_support_and_sixth_order_statistics():
    model,x,y=examples()
    seen=[]
    hook=model.start.register_forward_pre_hook(lambda module,args: seen.append(args[0]))
    forward(model,x,y[:,:96])
    hook.remove()
    expected=y[:,:96].sort(1).values[:,5::6].flatten(1).log1p()/4
    torch.testing.assert_close(seen[0][:,0,-96:],expected)
    for k in (0,95):
        with pytest.raises(ValueError):forward(model,x,y[:,:k])
    with pytest.raises(ValueError):forward(model,x[:,:96],y[:,:96])


def test_pairwise_corrected_rank_including_tied_cells():
    from scripts.repeat_five_ordinal import midpoints,balance
    model,x,y=examples()
    scores,target=step(model,x[:,:128],y,False)
    p=balance(scores,6)
    diffs=target[:,:,None]-target[:,None]
    center=diffs.sign().sum(2)*767/(2*31*768)
    loss=16*(midpoints(p)-.5-center).square().mean()-.25*(bins(target)[0]*p.log()).sum(-1).mean()
    torch.testing.assert_close(objective(scores,target),loss,rtol=0.,atol=1.e-12)


def test_determinism_and_controls():
    model,x,y=examples()
    a=x[:,:128].repeat(3,1,1)
    b=y.repeat(3,1,1)
    original={k:v.clone() for k,v in model.state_dict().items()}
    first,proof=adapt(model,a,b,47001,False,(2,4))
    again,other=adapt(model,a,b,47001,False,(2,4))
    negative,shift=adapt(model,a,b,47001,True,(2,))
    assert proof==other and [r[0] for r in proof[:2]]==[r[0] for r in shift]
    assert len(set(r[0] for r in proof))==4
    for k,v in model.state_dict().items():
        assert torch.equal(v,original[k])
        assert torch.equal(first[4][k],again[4][k])
    assert not torch.equal(negative[2]['start.weight'],first[2]['start.weight'])
    assert not torch.equal(first[2]['start.weight'],first[4]['start.weight'])
    assert np.isfinite([r[1] for r in proof]).all()
    with pytest.raises(ValueError):adapt(model,x.repeat(3,1,1),b,47001,False,(2,))
