import numpy as np
from scipy.stats import rankdata
import torch

from scripts import protein1048_net as net


def test_context_sees_no_hidden_queries():
    x = torch.randint(0,6,(3,41,11)).float()
    a = net.features(x[:,:,:5],net.VISIBLE)
    p = net.features(x[:,:,:5],net.VISIBLE)
    for i,channel in enumerate(net.VISIBLE):
        v = x[0,:,i].numpy()
        mid = (rankdata(v)-.5)/len(v)
        np.testing.assert_allclose(a[0,:,22+channel],3*(mid-.5),atol=2.e-7)
        np.testing.assert_allclose(a[0,:,33+channel],(v[:,None]==v).mean(1),atol=1.e-7)
    hidden = torch.arange(5,11)
    assert a.reshape(3,41,6,11)[:,:,:,hidden].count_nonzero()==0
    torch.testing.assert_close(a,p)


def test_delete_matches_literal_refit_with_fixed_features():
    torch.manual_seed(48)
    x = torch.randn(4,9,6,dtype=torch.float64)
    t = torch.randn(4,5,3,dtype=torch.float64)
    p = net.pooled(x,t)
    a = x[:,:5].reshape(-1,6)
    b = t.reshape(-1,3)
    for j in range(len(b)+1):
        keep = torch.arange(len(b))!=j
        c = torch.linalg.solve(a[keep].T@a[keep]+3*torch.eye(6),a[keep].T@b[keep])
        if j==len(b):
            torch.testing.assert_close(p[:,5:],x[:,5:]@c)
        else:
            torch.testing.assert_close(p[j//5,j%5],a[j]@c)


def test_relabeling_cells_and_reordering_people():
    torch.manual_seed(2)
    x = torch.randint(0,10,(3,60,11)).float()
    measured = [0,2,4,7,10]
    hidden = [1,3,5,6,8,9]
    model = net.Recover()
    def predict(values):
        return model(net.features(values[:,:,measured],measured),values[:,:17,hidden],hidden)
    first = predict(x)
    altered = x.clone()
    altered[:,17:,hidden] = 900
    for v,w in zip(first,predict(altered),strict=True):
        assert v.shape==(3,43,6)
        torch.testing.assert_close(v,w,rtol=0.,atol=0.)
        torch.testing.assert_close(v.mean(1),torch.full((3,6),.5))
    shuffled = torch.cat([x[:,:17].flip(1),x[:,17:].flip(1)],dim=1).flip(0)
    torch.testing.assert_close(first[0],predict(shuffled)[0].flip((0,1)),atol=1.e-5,rtol=0.)
    net.loss(first,net.ranks(x[:,17:,hidden])).sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters())


def test_same_draws_for_ablation_and_no_mix_in_final_steps():
    x = np.arange(6*512*11,dtype=np.float32).reshape(6,512,11)%17
    for step in (0,3700):
        for seed in range(5):
            full,u = net.variation(x,seed,step,'full')
            fixed,v = net.variation(x,seed,step,'fixed')
            clean,w = net.variation(x,seed,step,'clean')
            assert len(set(u))==5 and u==w and v==net.VISIBLE
            if step>=3600:
                assert u==net.VISIBLE
            np.testing.assert_array_equal(x,clean)
            np.testing.assert_array_equal(full,fixed)
            assert np.isfinite(full).all() and full.min()>=0
