import numpy as np
import torch

from scripts.repeat_five_categorical import Conditional, classify, correct, train
from scripts.repeat_pattern_target import thresholds, codes, BITS


def test_cutoffs_use_only_reference_and_handle_ties():
    x = torch.randint(0,200,(4,256,6), generator=torch.Generator().manual_seed(7))
    x[:,63:126,0] = 45
    x[1,:,2] = 0
    cut,code = classify(x[:,:128],x)
    for i,values in enumerate(x.numpy()):
        ref = thresholds(values[:128])
        np.testing.assert_array_equal(cut[i],ref)
        np.testing.assert_array_equal(code[i],codes(values,ref))
    assert not (code[1] & 4).any()


def test_ridge_matches_joint_rectangular_system_and_differentiates():
    gen = torch.Generator().manual_seed(20)
    a,b,u,v = [torch.randn((3,n,5),generator=gen,dtype=torch.float64,requires_grad=True)
               for n in (17,17,7,7)]
    r = torch.randn((3,17,11),generator=gen,dtype=torch.float64,requires_grad=True)
    for shared,local in ((True,True),(False,True),(True,False),(False,False)):
        design = torch.cat((a.flatten(0,1)*shared,torch.block_diag(*b)*local),1)
        query = torch.cat((u.flatten(0,1)*shared,torch.block_diag(*v)*local),1)
        x = torch.cat((design,torch.eye(design.shape[1],dtype=design.dtype)))
        y = torch.cat((r.flatten(0,1),torch.zeros(design.shape[1],11,dtype=r.dtype)))
        expected = query@torch.linalg.lstsq(x,y).solution
        actual = correct(a,b,u,v,r,shared,local)
        torch.testing.assert_close(actual.flatten(0,1),expected,rtol=0.,atol=2.e-12)
        if shared and local:
            actual.square().sum().backward()
            assert all(t.grad.isfinite().all() and t.grad.abs().max()>0 for t in (a,b,u,v,r))


def test_log_probability_restrictions_and_invariance_to_paired_order():
    torch.manual_seed(7)
    model = Conditional().double()
    visible = torch.randint(0,100,(3,147,5)).double()
    y = torch.randint(0,100,(3,128,6)).double()
    basis = torch.as_tensor(1.-2.*((BITS@BITS.T)%2))
    order = torch.as_tensor(BITS.sum(1))
    permutation = torch.randperm(128)
    for limit in (1,2,6):
        logits = model(visible,y,limit)
        assert logits.shape==(3,19,64)
        p = logits.softmax(-1)
        torch.testing.assert_close(p.sum(2),torch.ones_like(p[:,:,0]))
        if limit<6:
            assert (p.log()@basis)[:,:,order>limit].abs().max()<1.e-10
        if limit==1:
            prob = p@torch.as_tensor(BITS)
            prod = torch.where(torch.as_tensor(BITS).bool(),prob[:,:,None,:],1-prob[:,:,None,:]).prod(3)
            torch.testing.assert_close(p,prod,rtol=0.,atol=1.e-12)
        x = torch.cat([visible[:,permutation],visible[:,128:]],1)
        torch.testing.assert_close(model(x,y[:,permutation],limit),logits,rtol=0.,atol=1.e-11)
        torch.testing.assert_close(model(visible.flip(0),y.flip(0),limit).flip(0),logits,rtol=0.,atol=1.e-11)


def test_variable_panel_preserves_equal_size_and_joint_solution():
    torch.manual_seed(19)
    model = Conditional().double()
    x = torch.randint(0,10,(4,145,5)).double()
    y = torch.randint(0,10,(4,128,6)).double()
    expected = model(x,y,6)
    from scripts.repeat_five_categorical import predict
    out,gap = predict(model,list(x),y,6,check=True)
    torch.testing.assert_close(torch.stack(out),expected,rtol=0.,atol=2.e-11)
    assert gap<1.e-11
    out,gap = predict(model,[x[0,:140],*list(x[1:])],y,6,check=True)
    assert gap<1.e-11 and [len(v) for v in out]==[12,17,17,17]
    shuffle = torch.arange(127,-1,-1).expand(4,128)
    changed,_ = predict(model,list(x),y,6,permutation=shuffle)
    assert (torch.stack(changed)-expected).abs().max()>1.e-4


def test_matched_learning_is_reproducible():
    rng = np.random.default_rng(42)
    x,y = [rng.integers(0,10,(8,256,n)) for n in (5,6)]
    args = (x,y,np.array(['one']*8),np.ones(8)/8,np.arange(8),42701)
    states,trace = train(*args,steps=3,tail=2,every=1)
    again,second = train(*args,steps=3,tail=2,every=1)
    assert trace==second and len(trace)==3 and len(trace[0])==4
    for first,last in zip(states,again,strict=True):
        assert all(torch.equal(value,last[k]) for k,value in first.items())
    assert len(states)==3 and any(not torch.equal(z,states[1][k]) for k,z in states[0].items())
