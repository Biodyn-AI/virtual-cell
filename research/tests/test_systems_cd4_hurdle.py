import numpy as np
from scipy.special import ndtr
import torch

from scripts import systems_cd4_hurdle as m


def test_comparison_matches_enumeration():
    rng = np.random.default_rng(116)
    p,u,s = rng.random((3,4,9))
    scores,_ = m.win(*map(torch.from_numpy,[p,u,s]))
    expected = np.empty((4,9,9))
    for k,i,j in np.ndindex(expected.shape):
        a,b = p[k,i],p[k,j]
        gt = ndtr((u[k,i]-u[k,j])/np.hypot(s[k,i],s[k,j]))
        expected[k,i,j] = .5*(1-a)*(1-b)+a*(1-b)+a*b*gt
    np.testing.assert_allclose(scores,expected,rtol=0.,atol=2.e-15)
    torch.testing.assert_close(scores+scores.mT,torch.ones_like(scores))
    zero = torch.zeros(3,10)
    torch.testing.assert_close(m.win(zero,zero,zero+1)[0],torch.full((3,10,10),.5))


def test_reference_moments_ties_and_positive_singletons():
    y = torch.tensor([[0.,2,2,4],[0.,0,0,0],[0.,0,5,0]])
    t = m.statistics(y)
    torch.testing.assert_close(t[:,:,0],(y>0).float())
    torch.testing.assert_close(t[:,:,1],torch.tensor([[.125,.5,.5,.875],[.5]*4,[.375,.375,.875,.375]]))
    torch.testing.assert_close(t[:,:,2],torch.tensor([[0.,-1/6,-1/6,1/3],[0.]*4,[0.]*4]))


def test_local_and_shared_regressions():
    rng = np.random.default_rng(5)
    z = rng.normal(size=(4,22,6))
    t = rng.normal(size=(4,10,3))
    stats = m.solve(*map(torch.from_numpy,[z,t])).numpy()
    mean = t.mean(1,keepdims=True)
    x = z-z[:,:10].mean(1,keepdims=True)
    def fit(a,b):
        aa = np.vstack([a,np.sqrt(2)*np.eye(6)])
        return np.linalg.lstsq(aa,np.vstack([b,np.zeros((6,3))]),rcond=None)[0]
    shared = fit(x[:,:10].reshape(-1,6),(t-mean).reshape(-1,3))
    for i in range(4):
        local = fit(x[i,:10],t[i]-mean[i])
        q = x[i,10:]
        expected = np.column_stack([q@shared+mean[i],q@local+mean[i],np.tile(mean[i],(12,1))])
        np.testing.assert_allclose(stats[i],expected,atol=2.e-14)


def test_empty_positives_gradients_and_query_symmetry():
    torch.manual_seed(8)
    x = torch.randint(0,10,(2,36,6)).float()
    r = torch.randint(0,10,(2,16)).float()
    target = torch.zeros(2,20)
    model = m.Ordinal()
    scores = model(m.features(x),r)
    reverse = model(m.features(torch.cat([x[:,:16],x[:,16:].flip(1)],dim=1)),r)
    torch.testing.assert_close(scores.flip(1),reverse)
    for direct in [True,False]:
        model.zero_grad(set_to_none=True)
        objective = m.loss(model(m.features(x),r),target,direct)
        assert objective.shape==(3,) and objective.isfinite().all() and objective[-1]==0
        objective.sum().backward()
        assert all(w.grad.isfinite().all() and w.grad.abs().max()>0 for w in model.parameters())
