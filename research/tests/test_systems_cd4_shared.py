import numpy as np
import torch

from scripts import systems_cd4_shared as m
from scripts import systems_cd4_personal as personal


def test_ranks_with_ties_and_zero_profiles():
    x = np.random.default_rng(42).integers(0,7,(5,31,6))
    x[0] = 0
    values = torch.tensor(x,dtype=torch.float32)
    expected = np.stack([personal.features(v) for v in x])
    np.testing.assert_allclose(m.features(values),expected,atol=2.e-6)
    expected = np.stack([m.inputs.ranks(v) for v in x[:,:,0]])
    np.testing.assert_allclose(m.ranks(values[:,:,:1]).squeeze(2),expected,atol=1.e-7)


def test_joint_solution_matches_direct_penalized_least_squares():
    # Build the full design, including one shared and three distinct coefficient vectors.
    rng = np.random.default_rng(18)
    x,q,e = [rng.normal(size=s) for s in [(3,17,5),(3,7,5),(3,17,1)]]
    x -= x.mean(1,keepdims=True)
    joint,personal_only,pooled = m.updates(*map(torch.from_numpy,[x,q,e]))
    design = np.zeros((51,20))
    for i in range(3):
        design[17*i:17*i+17,:5] = x[i]
        design[17*i:17*i+17,5+5*i:10+5*i] = x[i]
    for output,select in [(joint,slice(None)),(personal_only,slice(5,None)),(pooled,slice(5))]:
        a = design[:,select]
        penalty = np.full(a.shape[1],2.)
        if output is joint:
            penalty[5:] = 8.
        coefficients = np.linalg.lstsq(np.vstack([a,np.diag(np.sqrt(penalty))]),
                                       np.r_[e.ravel(),np.zeros(len(penalty))],rcond=None)[0]
        full = np.zeros(20)
        full[select] = coefficients
        expected = np.stack([v @ (full[:5]+w) for v,w in zip(q,full[5:].reshape(3,5),strict=True)])
        np.testing.assert_allclose(output.squeeze(2),expected,atol=1.e-12)


def test_joint_gradient_and_symmetry():
    torch.manual_seed(915)
    model = m.Shared().double()
    z = torch.randn(4,23,24,dtype=torch.double)
    y = torch.rand(4,14,1,dtype=torch.double)
    p = model(z,y)
    assert p.shape==(4,9,4)
    torch.testing.assert_close(p.mean(1),torch.full((4,4),.5,dtype=p.dtype))
    torch.testing.assert_close(p.flip(0),model(z.flip(0),y.flip(0)))
    z2 = torch.cat([z[:,:14].flip(1),z[:,14:].flip(1)],1)
    torch.testing.assert_close(p.flip(1),model(z2,y.flip(1)))
    altered = y.clone()
    altered[0] = altered[0].flip(0)
    other = model(z,altered)
    torch.testing.assert_close(p[1:,:,[1,3]],other[1:,:,[1,3]])
    assert (p[1:,:,0]-other[1:,:,0]).abs().max()>1.e-5
    p[:,:,0].square().sum().backward()
    for w in model.parameters():
        assert w.grad.isfinite().all() and w.grad.abs().max()>0.


def test_labels_stay_within_person_and_within_split():
    counts = torch.arange(24.).reshape(2,12,1)
    expected = m.ranks(counts[:,:6])
    counts[:,6:] = 0
    torch.testing.assert_close(m.ranks(counts[:,:6]),expected)
    torch.testing.assert_close(m.ranks(counts[:,6:]),torch.full_like(expected,.5))
