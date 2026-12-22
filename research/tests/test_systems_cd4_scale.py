import numpy as np
import torch

from scripts import systems_cd4_scale as m


def test_monotonicity_and_identity_with_padding():
    torch.manual_seed(42)
    x = torch.randint(0,200,(2,143,6)).float()
    x[:,:,2] = 0
    z = torch.stack([m.precision.earlier.features(row[None])[0] for row in x])
    knot = m.knots(z)
    assert knot[2]==1
    ends = np.array([15,30])
    same = m.transform(z,ends,knot,np.zeros(12))
    torch.testing.assert_close(same,z,rtol=0.,atol=2.e-6)
    p = np.linspace(-2.,2.,12)
    mapped = m.transform(z,ends,knot,p)
    torch.testing.assert_close(mapped[:,:,:6],z[:,:,:6])
    torch.testing.assert_close(mapped[:,:,18:24],z[:,:,18:24])
    assert torch.all(torch.diff(mapped[:,:,12:18].gather(1,x.argsort(dim=1)),dim=1)>=0)
    padded = torch.cat([z,torch.zeros(2,7,z.shape[2])],dim=1)
    torch.testing.assert_close(m.transform(padded,ends,knot,p)[:,:143],mapped)


def test_labeled_set_excludes_test_block():
    class Check:
        def __call__(self,z,y,mode):
            assert mode=='full' and y.shape==(2,96)
            assert torch.all(y==z[:,:96,0])
            return z[:,96:],None
    z = torch.randn(2,150,30)
    y = z[:,:128,0].clone()
    order = np.stack([np.random.default_rng(i).permutation(128) for i in [3,7]])
    out = m.hidden([Check()],z,y,order)
    expected = y.numpy()
    np.testing.assert_allclose(out.mean(2),0.,atol=1.e-6)
    for i,ix in enumerate(order):
        v = expected[i,ix].reshape(4,32)
        np.testing.assert_allclose(out[i],v-v.mean(1,keepdims=True),atol=5.e-7)


def test_scale_fit_reproduces_augmented_least_squares_and_zero_effect():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(192,12))
    target = rng.normal(size=192)
    for shared in (True,False):
        design = x.reshape(192,2,6).sum(1) if shared else x
        width = design.shape[1]
        augmented = np.vstack([design,np.sqrt(.20)*np.eye(width)])
        expected = np.linalg.lstsq(augmented,np.r_[target,np.zeros(width)],rcond=None)[0]
        np.testing.assert_allclose(m.solve(x,target,shared),np.tile(expected,2 if shared else 1))
        assert not m.solve(x*0,target,shared).any()
        assert np.max(np.abs(m.solve(x,1.e5*target,shared)))==2.
