import numpy as np
import pytest
import torch

from scripts.repeat_five_attention import (
    Attention, METHODS, combine, estimate, gather, memory, train,
)
from scripts.repeat_five_rank import RankNet
from scripts.repeat_five_shared import Shared, predict
from scripts.repeat_percentile_projection import project


def test_compressed_retrieval_equals_explicit_cell_weights():
    torch.manual_seed(1)
    n,h,r,q,s,d = 5,4,11,7,16,12
    keys = torch.randn(n,h,s,r,dtype=torch.double).softmax(-1)
    values = torch.randn(n,h,r,d,dtype=torch.double)
    select = torch.randn(n,h,q,s,dtype=torch.double).softmax(-1)
    own,peers = memory(keys,values)
    local,other = gather(select,own,peers)
    for i in range(n):
        person = select[i]@keys[i]
        torch.testing.assert_close(person.sum(-1),torch.ones(h,q,dtype=torch.double))
        torch.testing.assert_close(local[i],person@values[i])
        cross = torch.cat([select[i]@keys[j] for j in range(n) if j!=i],-1)/(n-1)
        torch.testing.assert_close(cross.sum(-1),torch.ones(h,q,dtype=torch.double))
        rows = torch.cat([values[j] for j in range(n) if j!=i],1)
        torch.testing.assert_close(other[i],cross@rows)
    with pytest.raises(ValueError):
        memory(keys[:1],values[:1])


def test_exclude_self_from_peer_pool():
    torch.manual_seed(2)
    keys = torch.rand(3,4,16,9,dtype=torch.double).softmax(-1)
    values = torch.randn(3,4,9,12,dtype=torch.double)
    before = memory(keys,values)[1]
    values[0] += 3.
    after = memory(keys,values)[1]
    torch.testing.assert_close(before[0],after[0],atol=2.e-15,rtol=0.)
    torch.testing.assert_close(after[1:]-before[1:],torch.full_like(before[1:],1.5))


def fixture():
    torch.manual_seed(42)
    model = Shared(RankNet()).double().eval()
    x = [torch.randint(0,40,(128+i,5)).double() for i in (27,39,20)]
    y = torch.randint(0,20,(3,128,6)).double()
    idx = torch.arange(127,-1,-1).repeat(3,1)
    return model,x,y,idx,Attention().double().eval(),Attention().double().eval()


def test_zero_initialization_and_matched_replay():
    model,x,y,idx,net,control = fixture()
    with torch.inference_mode():
        baseline = predict(model,x,y)
        forecasts,effective = estimate(model,x,y,net,control,idx)
    assert effective.shape==(3,4) and effective.min()>1 and effective.max()<128
    for p,r in zip(forecasts,baseline,strict=True):
        assert p.shape==(9,*r.shape)
        torch.testing.assert_close(p,r.expand_as(p),atol=2.e-13,rtol=0.)


def test_order_equivariance_and_distinct_memory_controls():
    model,x,y,idx,net,control = fixture()
    with torch.inference_mode():
        for branch in net,control:
            branch.decoder[-1].weight.normal_(0.,.04)
        estimates,_ = estimate(model,x,y,net,control,idx)
        flipped = [v.flip(0) for v in x[::-1]]
        flipped = [torch.cat((v[-128:],v[:-128])) for v in flipped]
        reverse,_ = estimate(model,flipped,y.flip((0,1)),net,control,idx)
    for p,z in zip(estimates,reverse[::-1],strict=True):
        torch.testing.assert_close(p,z.flip(1),atol=2.e-13,rtol=0.)
        assert all((p[1]-p[j]).abs().max()>1.e-9 for j in range(9) if j!=1)
        torch.testing.assert_close(p.mean(1),torch.full_like(p.mean(1),.5))


def test_paired_training_trace_and_no_retrieval_updates_in_control():
    rng = np.random.default_rng(26)
    model = Shared(RankNet()).eval()
    x,y = rng.integers(0,12,(8,256,5)),rng.integers(0,10,(8,256,6))
    def run():
        return train(model,x,y,np.array(['one']*8),np.ones(8)/8,np.arange(8),40001,
                     steps=4,tail=2,every=1)
    states,trace = run()
    second,again = run()
    assert trace==again and len(trace)==4 and len(states)==2
    assert trace[0][1]==trace[0][2]
    assert all(torch.equal(one[k],two[k]) for one,two in zip(states,second,strict=True) for k in one)
    torch.manual_seed(40001)
    initial = Attention().state_dict()
    assert torch.equal(states[1]['keys.weight'],initial['keys.weight'])
    assert not torch.equal(states[0]['keys.weight'],initial['keys.weight'])
    assert all(p.grad is None for p in model.parameters())


def test_changes_use_only_original_matched_reference_point():
    rng = np.random.default_rng(49)
    parent = project(rng.random((39,6)))
    x = rng.random((2,9,39,6))
    out = combine(parent,x)
    assert tuple(out)==METHODS and len(out)==9
    p = np.stack([project(z) for z in x.mean(0)])
    expected = [project(parent+v-p[0]) for v in p[2:]]+[p[1],project(parent+p[1]-p[0])]
    for forecast,target in zip(out.values(),expected,strict=True):
        np.testing.assert_allclose(forecast,target,atol=1.e-14,rtol=0.)
