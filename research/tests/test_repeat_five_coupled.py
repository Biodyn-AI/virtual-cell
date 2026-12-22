import numpy as np
import torch

from scripts.repeat_five_rank import RankNet
from scripts.repeat_five_shared import Shared, predict, solve
from scripts.repeat_five_coupled import (
    METHODS, combine, estimate, penalties, penalty, reduce_personal, solve_shared, train)
from scripts.repeat_percentile_projection import project


def test_schur_complement_matches_unreduced_system_and_original_solve():
    rng = np.random.default_rng(411)
    n,m,t,k = 3,4,11,5
    a,b = rng.normal(size=(2,n,m,t,k))
    y = rng.normal(size=(n,t,m))
    design = np.zeros((n,m,t,(n+1)*m*k))
    for i in range(n):
        for j in range(m):
            start = ((i+1)*m+j)*k
            design[i,j,:,j*k:(j+1)*k] = a[i,j]
            design[i,j,:,start:start+k] = b[i,j]
    design = design.reshape(n*m*t,-1)
    terms = [torch.tensor(z) for z in (a,b,y)]
    blocks = reduce_personal(*terms)
    w = rng.normal(size=(m*k,m*k))
    p = w.T@w+np.eye(m*k)
    full = np.eye(design.shape[1])
    full[:m*k,:m*k] = p
    weights = np.linalg.solve(design.T@design+full,design.T@y.transpose(0,2,1).ravel())
    shared,local = solve_shared(blocks,torch.tensor(p))
    np.testing.assert_allclose(np.r_[shared.ravel(),local.ravel()],weights,atol=2.e-14,rtol=0.)
    torch.testing.assert_close(solve_shared(blocks,torch.eye(m*k,dtype=torch.double)),
                               solve(*terms),atol=2.e-14,rtol=0.)


def test_control_penalties_preserve_blocks_and_sign_change_preserves_spectrum():
    torch.manual_seed(24)
    w = torch.randn(144,144,dtype=torch.double)*.1
    original,joint,refit,cut,flipped = penalties(w,w)
    torch.testing.assert_close(original,torch.eye(144,dtype=w.dtype))
    assert torch.linalg.eigvalsh(joint).min()>=.25
    torch.testing.assert_close(torch.linalg.eigvalsh(joint),torch.linalg.eigvalsh(flipped))
    blocks = torch.arange(144)//24
    same = blocks[:,None]==blocks
    torch.testing.assert_close(joint[same],flipped[same])
    torch.testing.assert_close(joint[same],cut[same])
    assert not torch.any(cut[~same]) and not torch.any(refit[~same])
    assert not torch.allclose(cut,refit)
    assert not torch.allclose(flipped,joint)


def test_derivative_of_solve_and_restriction_to_marker_blocks():
    torch.manual_seed(29)
    a,b = torch.randn(2,2,3,7,2,dtype=torch.double)
    y = torch.randn(2,7,3,dtype=torch.double)
    blocks = reduce_personal(a,b,y)
    w = torch.randn(6,6,dtype=torch.double,requires_grad=True)
    def fitted(z):
        return solve_shared(blocks,penalty(z,3))[0]
    assert torch.autograd.gradcheck(fitted,w)
    solve_shared(blocks,penalty(w,3,independent=True))[0].sum().backward()
    assert not torch.any(w.grad[:2,2:]) and torch.any(w.grad[:2,:2])


def test_frozen_start_and_joint_estimates_are_equivariant():
    torch.manual_seed(77)
    model = Shared(RankNet()).double().eval()
    x = [torch.randint(0,17,(n,5)).double() for n in (141,151,154)]
    y = torch.randint(0,12,(3,128,6)).double()
    options = penalties(*torch.randn(2,144,144,dtype=torch.double)*.04)
    with torch.inference_mode():
        baseline = predict(model,x,y)
        out = estimate(model,x,y,options)
        flipped = [torch.cat((v[:128].flip(0),v[128:].flip(0))) for v in x[::-1]]
        again = estimate(model,flipped,y.flip((0,1)),options)
    for p,z,old in zip(out,again[::-1],baseline,strict=True):
        torch.testing.assert_close(p[0],old,atol=2.e-13,rtol=0.)
        torch.testing.assert_close(p,z.flip(1),atol=2.e-13,rtol=0.)
        torch.testing.assert_close(p.mean(1),torch.full_like(p.mean(1),.5))
        assert all((p[1]-p[j]).abs().max()>1.e-9 for j in (0,2,3,4))


def test_paired_training_trace_and_no_cross_marker_updates_in_control():
    rng = np.random.default_rng(26)
    model = Shared(RankNet()).eval()
    x,y = rng.integers(0,12,(8,256,5)),rng.integers(0,10,(8,256,6))
    def run():
        return train(model,x,y,np.array(['one']*8),np.ones(8)/8,np.arange(8),40701,
                     steps=4,tail=2,every=1)
    states,trace = run()
    second,again = run()
    assert trace==again and len(trace)==4 and len(states)==2
    assert trace[0][1]==trace[0][2]
    for first,later in zip(states,second,strict=True):
        assert torch.equal(first['w'],later['w'])
    assert torch.any(states[0]['w'][:24,24:]) and not torch.any(states[1]['w'][:24,24:])
    assert all(p.grad is None for p in model.parameters())


def test_changes_use_only_corresponding_uncoupled_forecasts():
    rng = np.random.default_rng(49)
    parent = project(rng.random((39,6)))
    x = rng.random((3,2,5,39,6))
    out = combine(parent,x)
    assert tuple(out)==METHODS and len(out)==9
    p = np.array([[project(z) for z in v] for v in x.mean(1)])
    changes = p[:,1:]-p[:,:1]
    expected = [project(parent+v) for v in changes.mean(0)[1:]]
    expected.extend(project(parent+v) for v in changes[:,0])
    expected.extend((p[0,1],project(p[:,1].mean(0)),project(parent+changes[:,0].mean(0))))
    for forecast,target in zip(out.values(),expected,strict=True):
        np.testing.assert_allclose(forecast,target,atol=1.e-14,rtol=0.)
