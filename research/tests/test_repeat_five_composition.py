import numpy as np
import pytest

from scripts.repeat_five_composition import (features, design, regress, directions, fits,
                                             METHODS, project_all, reduce_inputs)
from scripts.repeat_five_reliability import METHODS as EARLIER


def example():
    rng = np.random.default_rng(614)
    x = rng.poisson([0., .3, 5., 20., 100.], (3,128,5))
    query = [rng.poisson([0., .3, 5., 20., 100.], (i+73,5)) for i in range(3)]
    p = rng.random((3,10,128,6))
    t = rng.random((3,128,6))
    forecasts = [rng.random((10,len(q),6)) for q in query]
    return x,query,p,t,forecasts


def test_all_balances_and_per_person_normalization():
    x,q,_,_,_ = example()
    a = np.vstack([x[0],q[0]])
    level,balances,raw = features(a)

    def norm(v):
        return ((v-v.mean(0))/np.maximum(v.std(0),.15)).clip(-4,4)

    log = norm(np.log1p(a))
    np.testing.assert_allclose(raw,log,atol=2.e-14)
    np.testing.assert_allclose(level[:,0],norm(np.log1p(a.sum(1))),atol=2.e-14)
    np.testing.assert_allclose(level[:,1],norm(np.median(log,axis=1)),atol=2.e-14)
    for j in range(5):
        np.testing.assert_allclose(level[:,j+2],norm(np.log1p(np.delete(a,j,axis=1).sum(1))),atol=2.e-14)
    for mask in range(15):
        left = [0]+[j+1 for j in range(4) if mask & (1<<j)]
        right = [j for j in range(5) if j not in left]
        odds = np.log((a[:,left]+.5).sum(1)/(a[:,right]+.5).sum(1))
        np.testing.assert_allclose(balances[:,mask],norm(odds),atol=1.e-13)
    with pytest.raises(ValueError):
        features(-a)


def test_center_each_block_then_fit_against_explicit_augmented_design():
    x,_,p,t,_ = example()
    parts = design(features(x[0]),p[0].mean(0),32)
    assert [z.shape for z in parts]==[(128,k) for k in (14,30,30,12,10)]
    for z in parts:
        np.testing.assert_allclose(z.reshape(4,32,-1).mean(1),0.,atol=2.e-14)
    z = np.stack([design(features(v),r.mean(0),32)[1] for v,r in zip(x,p,strict=True)])
    shared,local = regress(z,t)
    for block,truth,penalty,coef in [(z.reshape(-1,30),t.reshape(-1,6),.1,shared),
                                     (z[1],t[1],1.,local[1])]:
        a = np.vstack([block,np.sqrt(len(block)*penalty)*np.eye(30)])
        b = np.vstack([truth,np.zeros((30,6))])
        np.testing.assert_allclose(coef,np.linalg.lstsq(a,b,rcond=None)[0],atol=3.e-13,rtol=0.)


def test_query_reversal_centering_and_permutation_control():
    x,q,p,t,f = example()
    original = list(directions(x,q,p,t,f))
    reversed_order = list(directions(x,[z[::-1] for z in q],p,t,[z[:,::-1] for z in f]))
    for i,(before,after) in enumerate(zip(original,reversed_order,strict=True)):
        assert before.shape==(len(q[i]),6,18)
        np.testing.assert_allclose(before,after[::-1],atol=3.e-13,rtol=0.)
        np.testing.assert_allclose(before.mean(0),0.,atol=2.e-14,rtol=0.)
        assert np.linalg.norm(before[:,:,:8]-before[:,:,10:])>.1


def test_reject_earlier_calibrated_predictors_before_fitting():
    names = ['raw',*EARLIER,'other']
    forecasts = np.ones((len(names),8,6))
    forecasts[1:-1] = np.nan
    cleaned,values = reduce_inputs(names,[forecasts])
    assert cleaned==['raw','other'] and np.isfinite(values[0]).all()
    with pytest.raises(ValueError):
        reduce_inputs(names[:-2],[forecasts[:-2]])


def test_other_cohorts_only_and_group_controls():
    rng = np.random.default_rng(21)
    blocks = {k:rng.normal(size=(112,87)) for k in 'abc'}
    grams = {k:z.T@z/len(z) for k,z in blocks.items()}
    w = fits(grams,exclude='b')
    assert list(w)==list(METHODS)
    grams['b'][:]=np.nan
    again = fits(grams,exclude='b')
    for key,ids in zip(METHODS,[[0,1],[2,3],[8,9],range(10,18),range(8)],strict=True):
        np.testing.assert_array_equal(w[key],again[key])
        np.testing.assert_array_equal(np.flatnonzero(w[key][68:]),list(ids))
    x = rng.normal(size=(73,6,86))
    assert all(v.shape==(73,6) for v in project_all(x,w).values())
