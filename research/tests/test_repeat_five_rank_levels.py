import numpy as np
import pytest
from scripts.repeat_five_rank_levels import features,moments,fit,predict,original
from scripts.repeat_five_slopes import moments as parent_moments,fit as parent_fit


def example(seed=7):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(17,6,127))*.05
    x-=x.mean(0)
    p=rng.dirichlet(np.ones(64),17)
    rank=rng.uniform(.25,.75,(17,6))
    rank+=.5-rank.mean(0)
    return x,p,rank,rng.random(rank.shape)


def test_level_and_bit_forecasts_recompose_exactly():
    x,p,r,_=example()
    z=features(x,p,r,np.random.default_rng(42))
    np.testing.assert_array_equal(z[:,:,:127],x)
    np.testing.assert_allclose(z[:,:,127]+z[:,:,128],r-.5,atol=1.e-14)
    np.testing.assert_allclose(z[:,:,129],r-.5)
    assert sorted(map(tuple,z[:,:,128]))==sorted(map(tuple,z[:,:,130]))
    assert not np.array_equal(z[:,:,128],z[:,:,130])


def test_reproduction_and_exclusion():
    fits={};prior={}
    for site in range(3):
        x,p,r,y=example(site)
        z=features(x,p,r,np.random.default_rng(42))
        fits[site]=moments(z,y)
        prior[site]=parent_moments(x,y)
        np.testing.assert_allclose(original(fits[site]),prior[site],atol=1.e-14)
    w,errors=fit(fits,2)
    assert max(errors.values())<1.e-10
    assert w.shape==(6,6,131)
    assert np.all(w[0,:,128:]==0.) and np.all(w[1,:,127]==0.)
    assert np.all(w[2,:,[127,128,130]]==0.)
    assert np.all(w[3,:,128:130]==0.)
    np.testing.assert_array_equal(w[4],np.repeat(w[4,:1],6,0))
    fits[2][:]=np.nan
    np.testing.assert_array_equal(w,fit(fits,2)[0])
    good,_=parent_fit(prior,2)
    assert not np.allclose(good[-1],w[-1,:,:127])
    out=predict(z,w)
    assert out.shape==(8,len(r),6) and 0<=out.min()<=out.max()<=1
    np.testing.assert_allclose(out.mean(1),.5,atol=1.e-12)
    np.testing.assert_array_equal(out[0],r)


def test_rejects_unknown_cohort_and_bad_inputs():
    x,p,r,y=example()
    with pytest.raises(ValueError):
        fit({'a':np.zeros((6,132,132))},'b')
    with pytest.raises(ValueError):
        features(x,p,r+.1,np.random.default_rng())
    with pytest.raises(ValueError):
        moments(x,y)
