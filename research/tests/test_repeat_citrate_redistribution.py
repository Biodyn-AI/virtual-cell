import numpy as np
import pytest
from scripts import repeat_citrate_redistribution as r


def sample(n, seed=111):
    rng = np.random.default_rng(seed)
    mass = rng.uniform(.002, .27, n)
    donors = np.arange(n)//2
    inputs = rng.dirichlet(np.ones(6), size=(n, 6))*mass[:,None,None]
    truth = rng.dirichlet(np.ones(6), size=n)*mass[:,None]
    return inputs, mass, donors, truth


def test_anchor_half_weights_tie_order_and_donor_weighting():
    inputs,m,d,y = sample(10)
    y = (inputs[:,0]+inputs[:,4])/2
    np.testing.assert_array_equal(r.choice(inputs,d,y),[.5,0,0,0,.5,0])
    x = np.broadcast_to(inputs[:,:1],inputs.shape)
    np.testing.assert_array_equal(r.choice(x,d,y),[0,0,0,0,.5,.5])
    # Replicating both specimens for one donor does not upweight that donor.
    twice = np.r_[np.arange(10),0,1]
    np.testing.assert_array_equal(r.choice(inputs,d,y),r.choice(inputs[twice],d[twice],y[twice]))


def test_contrast_matrix_matches_direct_prediction():
    x = np.arange(37)[None,:]*.02
    b = np.sin(np.arange(222)).reshape(37,6)
    for mode in ('joint','diagonal','bias','no_bias'):
        design = r.design(x,mode)
        chosen = np.ones_like(b, dtype=bool)
        if mode=='diagonal':
            chosen[:-1] = np.tile(np.eye(6,dtype=bool),(6,1))
        if mode=='bias':chosen[:-1]=False
        if mode=='no_bias':chosen[-1]=False
        expected = x@(b*chosen)
        np.testing.assert_allclose(design@b[chosen],expected-expected.mean(),rtol=0.,atol=1.e-13)


def test_projection_and_shift_invariance():
    z = np.array([[-.1,.4,.7,0,0,0],[.5,.5,.5,.5,.5,.5]])
    q = r.project(z)
    np.testing.assert_allclose(q[0],[0,.35,.65,0,0,0],atol=1.e-14)
    np.testing.assert_allclose(q[1],1./6)
    np.testing.assert_allclose(r.project(z+2),q,atol=1.e-14)


def test_fit_two_solvers_and_full_mass():
    x,m,d,y = sample(18)
    held,h,_,_ = sample(3,311)
    out,meta = r.forecast(x,m,d,y,held,h,verify=True)
    assert out.shape==(9,3,6) and len(set(r.NAMES))==9
    assert meta['gradient']<1.e-8 and meta['replay']<1.e-7
    assert out.min()>=0 and np.isfinite(out).all()
    np.testing.assert_allclose(out.sum(2),np.broadcast_to(h,(9,3)),atol=1.e-14,rtol=0.)
    # Joint reordering of the six isotope channels preserves total error.
    ix = [2,0,5,4,3,1]
    rotated,_ = r.forecast(x[:,:,ix],m,d,y[:,ix],held[:,:,ix],h)
    np.testing.assert_allclose(rotated,out[:,:,ix],atol=1.e-10,rtol=0.)
    with pytest.raises(ValueError):
        r.forecast(x,m,d,y*np.nan,held,h)
    with pytest.raises(ValueError):
        r.forecast(x,m,d,y,held,h*0.)


def test_no_change_when_all_inputs_are_correct():
    x,m,d,y = sample(8)
    x[:] = y[:,None]
    out,_ = r.forecast(x,m,d,y,x[:2],m[:2],verify=True)
    np.testing.assert_allclose(out,np.broadcast_to(y[:2],out.shape),atol=1.e-13,rtol=0.)
