import numpy as np
import pytest
import torch

from vhcell import systems_profile_shape as m
from vhcell import systems_response_basis as old
from vhcell.systems_cis_dynamics import Inputs


def test_kernel_agrees_with_naive_full_ridge_with_all_landmarks():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(27,11))
    train = np.arange(len(x))<18
    y = rng.normal(size=(len(x),3))
    y[~train] = np.nan
    y[3,2] = np.nan
    center = np.nanmedian(y[train],0)
    scale = np.maximum(.025,np.nanmedian(abs(y[train]-center),0))
    residual = np.nan_to_num((y[train]-center)/scale).clip(-4,4)
    gram = np.array([[1/(1+np.sum((a-b)**2)/2) for b in x[train]] for a in x])
    w = np.linalg.solve(gram[train]+.19*np.eye(train.sum()),residual)
    expected = center+scale*(gram[~train]@w)
    np.testing.assert_allclose(m.kernel(x,y,train,landmarks=18,penalty=.19),expected,atol=2e-8)
    for k in (0,-1):
        with pytest.raises(ValueError):
            m.kernel(x,y,train,landmarks=k)


def test_hinges_continuous_and_linear_control_same_dimensions():
    x = torch.tensor([[-2.,-1.,0.,1.,2.]])
    features = m.hinges(x,True)
    linear = m.hinges(x,False)
    assert features.shape==linear.shape==(1,15)
    torch.testing.assert_close(features[:,:5],x)
    torch.testing.assert_close(features[:,5:10],torch.relu(x-1))
    torch.testing.assert_close(features[:,10:],torch.relu(-x-1))
    assert not linear[:,5:].any()


def test_coincident_landmarks_and_holdout_independence():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(48,7))
    x[:18] = 0.
    train = np.arange(len(x))<34
    y = rng.normal(size=(len(x),1))
    y[~train] = np.nan
    p = m.kernel(x,y,train,landmarks=27)
    x[-1] += 1.e3
    q = m.kernel(x,y,train,landmarks=27)
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p[:-1],q[:-1],atol=1.e-10)


def test_single_and_multiple_clocks_do_not_read_held_observations():
    torch.set_num_threads(1)
    rng = np.random.default_rng(32)
    n=48
    def block(k):
        return rng.random((n,k))
    x=Inputs(block(5),block(3),block(3),block(3),block(1).ravel()+1,block(1).ravel()+2,
             np.zeros(3),np.arange(1,4))
    panels = block(8),block(4)
    train = np.arange(n)<34
    for d in (1,3):
        y=block(d)
        y[~train] = np.nan
        y[1,0] = np.nan
        def run():
            return m.fit(x,panels,y,train,seeds=(15,),epochs=1)
        p,q=run(),run()
        assert tuple(p)==m.NEW
        for key in p:
            assert p[key].shape==(14,d)
            assert np.isfinite(p[key]).all()
            np.testing.assert_equal(p[key],q[key])
        y[-1,0] = 0.
        with pytest.raises(ValueError):
            run()


def test_calibration_reconstructs_frozen_ensembles():
    rng=np.random.default_rng(77)
    y=rng.normal(size=(37,3))
    base={k:rng.normal(size=(9,3)) for k in m.BASE}
    cross={k:rng.normal(size=y.shape) for k in m.BASE}
    p,w,diag=m.combine(base,cross,y)
    assert tuple(p)==m.NAMES
    assert m.EARLIER==old.stacks()['stack_no_regions']
    assert m.stacks()['shape']==('shape_net','shape_kernel',*m.EARLIER)
    for name,members in m.stacks().items():
        np.testing.assert_allclose(np.sum(w[name],axis=0),1.)
        assert diag[name]['max_gap']<1.e-5
        np.testing.assert_allclose(p[name],sum(base[v]*w[name][i] for i,v in enumerate(members)))
