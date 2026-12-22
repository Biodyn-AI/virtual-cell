"""Cross-person corrections must match the joint, fully expanded ridge fit."""
import numpy as np
import torch

from scripts import repeat_five_shared as model
from scripts.repeat_five_rank import RankNet


def test_schur_against_joint_solve():
    rng = np.random.default_rng(42)
    a, b = [rng.normal(size=(3, 6, 8, 4)) for _ in range(2)]
    y = rng.normal(size=(3, 8, 6))
    v, w = model.solve(*map(torch.tensor, [a,b,y]), shared_penalty=.25)
    for j in range(6):
        x = np.zeros((24, 16))
        for i in range(3):
            block = x[8*i:8*(i+1)]
            block[:, :4] = a[i, j]
            block[:, 4*(i+1):4*(i+2)] = b[i, j]
        expected = np.linalg.lstsq(np.vstack([x,np.diag([.5]*4+[1.]*12)]),
                                   np.r_[y[:,:,j].ravel(),np.zeros(16)], rcond=None)[0]
        np.testing.assert_allclose(v[j].numpy(),expected[:4],atol=1e-12)
        np.testing.assert_allclose(w[:,j].numpy().ravel(),expected[4:],atol=1e-12)


def test_local_only_matches_pretraining_and_excludes_other_people():
    torch.manual_seed(4)
    base = RankNet().double()
    modelled = model.Shared(base)
    x = torch.randint(0, 20, (3, 47, 5)).double()
    y = torch.randint(0, 15, (3, 16, 6)).double()
    other = y.clone()
    other[1:] = other[1:].flip(1)
    direct, start = base(x, y)
    local, initial = modelled(x, y, shared=False)
    torch.testing.assert_close(local,direct)
    torch.testing.assert_close(initial,start)
    torch.testing.assert_close(local[0],modelled(x, other, shared=False)[0][0])
    assert not torch.allclose(modelled(x,y)[0][0],modelled(x,other)[0][0])


def test_gradients_and_order():
    torch.manual_seed(98)
    m = model.Shared(RankNet().double())
    x = torch.randint(0, 20, (3, 36, 5)).double()
    y = torch.randint(0, 15, (3, 12, 6)).double()
    estimate, _ = m(x,y)
    reverse = torch.cat([x[:,:12].flip(1),x[:,12:].flip(1)],dim=1).flip(0)
    torch.testing.assert_close(estimate,m(reverse,y.flip(0,1))[0].flip(0,1))
    estimate.square().sum().backward()
    for head in [m.base.map,m.shared]:
        assert head.weight.grad.abs().max().item()>0


def test_variable_number_of_queries():
    torch.manual_seed(3)
    m = model.Shared(RankNet().double())
    x = torch.randint(0, 20, (3, 36, 5)).double()
    y = torch.randint(0, 15, (3, 12, 6)).double()
    estimates = model.predict(m, list(x), y)
    torch.testing.assert_close(torch.stack(estimates), m(x,y)[0])
    ragged = model.predict(m,[x[0],x[1,:23],x[2,:31]],y)
    assert [len(r) for r in ragged]==[24,11,19]
    torch.testing.assert_close(ragged[1].mean(0),torch.full((6,),.5,dtype=torch.double))


def test_source_sampling_and_label_isolation():
    sources = np.repeat(np.arange(4),9)
    for _ in range(24):
        chosen = model.episode(sources,np.full(len(sources),1/len(sources)))
        assert len(set(chosen.tolist()))==8 and len(set(sources[chosen]))==1
    x = torch.full((8, 256, 5), 10.)
    y = torch.full((8, 256, 6), 13.)
    for step in range(3):
        torch.manual_seed(34)
        first = model.simulate(x,y,step)[0]
        torch.manual_seed(34)
        second = model.simulate(x,7*y,step)[0]
        assert torch.equal(first,second)
