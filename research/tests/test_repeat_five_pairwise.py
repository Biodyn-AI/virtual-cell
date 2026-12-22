import numpy as np
import pytest
import torch

from scripts import repeat_five_pairwise as pw
from scripts.repeat_five_rank import RankNet
from scripts.repeat_five_shared import Shared, predict
from scripts.repeat_percentile_learning import ranks


def test_order_ties_reconstruct_midranks():
    y = torch.tensor([[[1.,0.],[1.,2.],[3.,0.],[4.,5.]]])
    a = pw.outcomes(y)
    assert a.shape==(1,2,4,4)
    torch.testing.assert_close(a.mean(-1).transpose(1,2),ranks(y)[0])
    torch.testing.assert_close(a+a.transpose(-2,-1),torch.ones_like(a))
    assert a[0,0,1,0]==.5 and a[0,1,1,0]==1.


def test_pairwise_comparison_matches_scalar_formula_and_is_equivariant():
    torch.manual_seed(1)
    r = torch.randn(2,7,6,dtype=torch.float64)
    h = torch.randn(2,7,12,dtype=torch.float64)
    mu = 4*(r-.5)+h[:,:,:6]
    scale = torch.exp(1.5*torch.tanh(h[:,:,6:]))
    direct = torch.zeros_like(r)
    for i in range(7):
        for j in range(7):
            size = ((scale[:,i]**2+scale[:,j]**2)/2).sqrt()
            direct[:,i] += ((mu[:,i]-mu[:,j])/size).sigmoid()/7
    value = pw.expected(r,h,'pair',chunk=3)
    torch.testing.assert_close(direct,value,rtol=0.,atol=1.e-14)
    torch.testing.assert_close(value.mean(1),torch.full_like(r[:,0],.5))
    order = torch.randperm(7)
    torch.testing.assert_close(pw.expected(r[:,order],h[:,order],'pair'),value[:,order])
    h[:,:,6:] = 0.
    torch.testing.assert_close(pw.expected(r,h,'pair'),pw.expected(r,h,'fixed'))


def test_pair_gradient_and_deletions():
    torch.manual_seed(2)
    r = torch.rand(1,4,6,dtype=torch.float64)
    y = torch.randint(0,3,r.shape).double()
    a = pw.outcomes(y)
    h = torch.randn(1,4,12,dtype=torch.float64,requires_grad=True)
    assert torch.autograd.gradcheck(lambda z:pw.objective(r,z,a,'pair'),h,fast_mode=True)
    for k in pw.TRAIN:
        g = torch.autograd.grad(pw.objective(r,h,a,k),h)[0]
        assert torch.isfinite(g).all() and g[:,:,:6].abs().sum()>0
        assert bool(g[:,:,6:].abs().sum()>0)==(k in ('rank','pair'))
    with pytest.raises(ValueError):pw.expected(r,h,'absent')


def test_variable_panel_features_match_shared_network_without_changing_original():
    torch.manual_seed(3)
    torch.set_num_threads(1)
    net = Shared(RankNet()).double().eval()
    before = {k:v.clone() for k,v in net.state_dict().items()}
    panels = [torch.randint(0,10,(n,5)).double() for n in (134,137,135)]
    y = torch.randint(0,6,(3,128,6)).double()
    bank = pw.features(net,panels,y,steps=0)
    match = predict(net,panels,y)
    for x,(f,r),m in zip(panels,bank,match,strict=True):
        assert f.shape==(len(x)-128,114) and not f.requires_grad
        torch.testing.assert_close(r,m)
        torch.testing.assert_close(f[:,96:102],4*(m-.5))
    pw.features(net,panels,y,steps=2)
    for k,v in net.state_dict().items():assert torch.equal(v,before[k])


def test_batch_and_separate_inference_agree():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    net = Shared(RankNet()).double().eval()
    x = torch.randint(0,8,(3,141,5)).double()
    y = torch.randint(0,8,(3,128,6)).double()
    bank = pw.features(net,list(x),y)
    a,b = pw.batch(net,x,y)
    torch.testing.assert_close(a,torch.stack([z[0] for z in bank]),atol=2.e-10,rtol=0.)
    torch.testing.assert_close(b,torch.stack([z[1] for z in bank]),atol=2.e-10,rtol=0.)


def test_paired_simulated_training_is_reproducible():
    torch.manual_seed(4)
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    x = rng.integers(0,12,(12,256,5))
    y = rng.integers(0,8,(12,256,6))
    net = Shared(RankNet())
    args = (net,x,y,np.array(['a']*12),np.full(12,1/12),np.arange(12),43501)
    first,trace = pw.train(*args,steps=2,tail=2,every=1)
    again,second = pw.train(*args,steps=2,tail=2,every=1)
    assert trace==second and len(trace)==2 and len(trace[0])==5
    assert tuple(first)==pw.TRAIN
    for name in first:
        for k,v in first[name].items():assert torch.equal(v,again[name][k])
