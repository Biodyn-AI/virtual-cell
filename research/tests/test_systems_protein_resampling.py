"""Synthetic checks of 971 before touching the historical training bank."""
import numpy as np
import torch

from scripts import systems_protein_twins as twin
from scripts import systems_protein_mixtures as mixed
from scripts import systems_protein_resampling as m


def example():
    rng = np.random.default_rng(117)
    return (rng.poisson(2,(6,768,5)).astype('f'),rng.poisson(1,(6,768,6)).astype('f'))


def test_identical_draw_and_loss():
    x,y = example()
    torch.manual_seed(31)
    model = twin.Twins()
    for mode in ('natural','shift','permuted'):
        rng = np.random.default_rng(6)
        take = mixed.select(torch.tensor(y),rng,mode)
        ix = np.arange(6)[:,None],take
        labels = torch.tensor(y[ix])
        final,prior = model(twin.features(torch.tensor(x[ix])),labels[:,:128])
        rank = twin.ranks(labels[:,128:])
        expected = torch.stack([((final-rank)**2).mean(),.15*((prior-rank)**2).mean()])
        same = np.random.default_rng(6)
        actual = m.step(model,x,y,same,mode)
        assert torch.equal(actual,expected)
        assert same.bit_generator.state==rng.bit_generator.state
        actual.sum().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_seed_restart():
    x,y = example()
    bank = x.reshape(18,256,5),y.reshape(18,256,6),[(np.arange(6),np.ones(6)/6,np.arange(18).reshape(6,3))]
    net,trace = m.fit(bank,5964,'shift',steps=2)
    copy,again = m.fit(bank,5964,'shift',steps=2)
    assert type(net)==twin.Twins and trace.shape==(2,2)
    assert np.array_equal(trace,again)
    assert all(torch.equal(p,q) for p,q in zip(net.parameters(),copy.parameters(),strict=True))


def test_names_and_packet():
    assert m.NAMES==['resampling971/'+str(k) for k in (5964,6964,7964,'prior','displaced','natural','permuted','shift')]
    assert m.STEPS==4000 and m.SEEDS==(5964,6964,7964)
    torch.manual_seed(97)
    nets={(s,c):twin.Twins().eval() for s in m.SEEDS for c in m.MODES}
    z = torch.randn((4,161,25))
    y = torch.randint(0,5,(4,128,6)).float()
    ends = np.cumsum([32,19,24,33])
    out=m.forecasts(nets,z,y,ends)
    assert out.shape==(8,108,6) and np.isfinite(out).all()
    np.testing.assert_array_equal(out[:3].mean(0),out[-1])
    for key,index in [('shift',7),('natural',5),('permuted',6)]:
        forecasts=np.stack([twin.infer(nets[seed,key],z,y,ends) for seed in m.SEEDS])
        np.testing.assert_allclose(forecasts.mean(0)[0],out[index])
        if key=='shift':
            np.testing.assert_allclose(forecasts.mean(0)[1:],out[3:5])
    for part in np.split(out,ends[:-1],axis=1):
        np.testing.assert_allclose(part.mean(1),.5,atol=2e-12,rtol=0.)
