import numpy as np
import pytest

from scripts import repeat_five_enriched as enriched
from scripts import repeat_five_multilevel as previous
from scripts.repeat_five_pattern import BITS


def sample(seed=0):
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.full(64,.05),(44,12)),rng.integers(0,64,12)


def test_removing_extra_columns_recovers_parent_fit_and_prediction():
    p,y = sample()
    g = enriched.moments(p,y)
    assert g.shape==(2,63,45,45)
    reduced = enriched.reduce(g)
    np.testing.assert_allclose(previous.moments(p[:36],y),reduced,atol=2.e-15)
    reference = previous.fit({'a':reduced},None)
    w = np.zeros((7,2,63,44))
    w[:,:,:,:36] = reference
    np.testing.assert_allclose(enriched.predict(p,w),previous.predict(p[:36],reference),atol=1.e-13)


def test_exact_exclusion_and_separate_refits():
    grams = {k:enriched.moments(*sample(j)) for j,k in enumerate('abc')}
    weights = enriched.fit(grams,'b')
    assert weights.shape==(7,2,63,44)
    grams['b'][:] = np.nan
    np.testing.assert_array_equal(weights,enriched.fit(grams,'b'))
    del grams['b']
    np.testing.assert_array_equal(weights,enriched.fit(grams,None))
    for k,index in enumerate((36,37,38,39,43,43,43)):
        active = set(np.flatnonzero(abs(weights[k]).max((0,1))))
        omitted = {4:{27},5:{34,35}}.get(k,set())
        assert active==(set(range(36))|{index})-omitted
    with pytest.raises(ValueError):
        enriched.fit(grams,'z')


def test_direct_duplicates_collapse_and_preserve_marginals():
    p,y = sample()
    p[36:] = p[-1]
    theta = enriched.fit({'a':enriched.moments(p,y)},None)
    v = enriched.predict(p,theta)
    assert v.shape==(8,len(y),64) and v.min()>=0.
    np.testing.assert_allclose(v.sum(2),1.,atol=1.e-12)
    np.testing.assert_allclose(v[-2]@BITS,v[-1]@BITS,atol=1.e-12)
    for j in range(4):
        np.testing.assert_allclose(v[j],v[-1],atol=1.e-12)


def test_invalid_scores_and_inputs():
    p,y = sample()
    with pytest.raises(ValueError):
        enriched.moments(p,y+64)
    with pytest.raises(ValueError):
        enriched.moments(p[:-1],y)
    p[-1,0,0] = -1.e-6
    with pytest.raises(ValueError):
        enriched.moments(p,y)
