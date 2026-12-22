import numpy as np
import pytest

from scripts.repeat_five_pattern import probabilities,ORDER,W,BITS
from scripts.repeat_five_raking import direct,align,features,moments,fit,predict,base
from scripts import repeat_five_weighted as previous


def sample(seed=26):
    rng=np.random.default_rng(seed)
    return rng.dirichlet(np.full(64,.1),(37,31)),rng.integers(0,64,31)


def test_alignment_preserves_log_associations_and_matches_margins():
    p,_=sample()
    out,report=direct(p)
    assert out.shape==(8,len(p[0]),64) and out.min()>0.
    z=.999*p[[5,11,33,34,35,36]]+.001/64.
    target=z.mean(0)@BITS
    assert np.abs(out@BITS-target).max()<1.e-10
    assert np.abs(((np.log(out[:6])-np.log(z))@W)[:,:,ORDER>1]).max()<1.e-8
    np.testing.assert_allclose(out[-1],out[:6].mean(0))
    assert report['sweeps']>0


def test_independent_laws_reduce_to_the_same_product():
    rng=np.random.default_rng(42)
    p=probabilities(rng.uniform(.05,.95,(9,6)))
    target=rng.uniform(.05,.95,(9,6))
    result,_=align(p,target)
    np.testing.assert_allclose(result,probabilities(target),atol=1.e-11,rtol=0.)


def test_sparse_one_hot_and_invalid_input():
    p=np.eye(64)[np.arange(37)[:,None]%64]
    y,_=direct(p)
    assert y.min()>0.
    with pytest.raises(ValueError):
        direct(p[:36])
    with pytest.raises(ValueError):
        align(p[:,0],np.full((37,6),.5))


def test_feature_blocks_and_previous_forecast():
    p,y=sample()
    q,_=direct(p)
    x=features(p,q)
    assert x.shape==(109,len(y),64)
    assert abs(x[97:]@BITS).max()<2.e-10
    old_p=np.concatenate([p,np.repeat(p[36:],8,axis=0)])
    old_g=previous.moments(old_p,y)
    g=moments(p,q,y)
    earlier=previous.fit({'one':old_g},None)[5]
    assert g.shape==(2,6,110,110)
    baseline=base({'one':g},None)
    np.testing.assert_allclose(baseline[:,:,:92],earlier[:,:,:92],atol=2.e-11,rtol=0.)
    old_out=previous.predict(old_p,np.repeat(earlier[None],7,axis=0))[0]
    new_out=predict(p,q,np.repeat(baseline[None],7,axis=0))[0]
    np.testing.assert_allclose(old_out,new_out,atol=2.e-11,rtol=0.)


def test_exclusion_and_controls():
    p,y=sample()
    q,_=direct(p)
    g=moments(p,q,y)
    grams={'a':g,'b':g.copy()}
    w=fit(grams,'b')
    grams['b'][:]=np.nan
    np.testing.assert_array_equal(w,fit(grams,'b'))
    assert w.shape==(7,2,6,109)
    assert not w[0,:,:,97:].any() and not w[1,:,:,96].any()
    assert not w[2,:,:,100:102].any() and not w[3,:,:,97:99].any()
    assert not w[4,:,:,[99,102]].any()
    assert not w[5,:,:,97:103].any() and not w[6,:,:,103:].any()
    out=predict(p,q,w)
    assert out.min()>=0 and out.shape==(8,len(y),64)
    np.testing.assert_allclose(out.sum(2),1.,atol=1.e-12)
    np.testing.assert_allclose(out[-2]@BITS,out[-1]@BITS,atol=1.e-12)
