"""Calibrate mixtures on other drug pairs, with equal importance per pair."""
import numpy as np
import pytest

from scripts import repeat_nci_surface_stack as fit


def test_weights_follow_each_dose_and_preserve_constant_target():
    rng = np.random.default_rng(411)
    z = rng.normal(size=(90,8,2))
    w = np.linspace(.1,.8,8)
    y = z[:,:,0]*w+z[:,:,1]*(1-w)
    pairs = np.repeat(np.arange(30).astype(str),3)
    fitted = fit.learn(z,y,pairs,by_dose=True)
    np.testing.assert_allclose(fitted[:,0],w,atol=.001)
    np.testing.assert_allclose(fitted.sum(1),1.)
    assert np.all(fitted>=0.)
    pooled = fit.learn(z,y,pairs,by_dose=False)
    assert np.allclose(pooled,pooled[:1])
    a = fit.predict(z,fitted)
    np.testing.assert_allclose(a,y,atol=.001)
    twice = np.r_[np.arange(len(z)),np.arange(12)]
    other = fit.learn(z[twice],y[twice],pairs[twice],by_dose=True)
    np.testing.assert_allclose(fitted,other,rtol=0.,atol=1.e-9)


def test_other_pairs_only_and_ties():
    x = np.arange(60*8).reshape(60,8)/200.
    z = np.stack((x,x+2,x+1),-1)
    pairs = np.repeat(np.arange(30).astype(str),2)
    ids = fit.folds(pairs)
    assert len(set(ids))==5 and np.all(ids[::2]==ids[1::2])
    np.testing.assert_array_equal(fit.folds(pairs[::-1]),ids[::-1])
    y = x+.1
    changed = y.copy()
    changed[ids==0] += 1.5
    p,_ = fit.crossfit(z,y,pairs,by_dose=True)
    q,_ = fit.crossfit(z,changed,pairs,by_dose=True)
    np.testing.assert_array_equal(p[ids==0],q[ids==0])
    assert not np.array_equal(p[ids!=0],q[ids!=0])
    with pytest.raises(ValueError):
        fit.learn(z,y[:,0],pairs,by_dose=False)
    with pytest.raises(ValueError):
        fit.crossfit(z,y,np.repeat('same',len(y)),by_dose=True)
