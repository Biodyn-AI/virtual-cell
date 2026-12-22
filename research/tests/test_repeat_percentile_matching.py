import numpy as np
import pytest

from scripts.repeat_percentile_matching import matching, weights, pooled
from scripts.repeat_percentile_score import percentile


def test_split_fractional_quarter_and_drop_self():
    x = np.array([0,1,-1,1,3,7,9]).reshape(-1,1)
    soft,near = weights(x)
    np.testing.assert_allclose(near[0],np.array([0,1,1,1,0,0,0])/3)
    np.testing.assert_allclose(near[-1],np.array([0,0,0,0,1,2,0])/3)
    for kernel in [soft,near]:
        np.testing.assert_allclose(kernel.sum(1),1)
        np.testing.assert_array_equal(kernel.diagonal(),0)
    with pytest.raises(ValueError):
        weights(x[:1])


def test_fit_matches_naive_weighted_least_squares():
    rng = np.random.default_rng(334)
    x,y = rng.normal(size=(2,7,128,6))
    soft,near = weights(rng.normal(size=(7,4)))
    fit = pooled(x,y,np.stack([soft,near]))
    for j,w in enumerate([soft,near]):
        for i in range(len(x)):
            scale = np.sqrt(w[i])[:,None,None]
            a = np.vstack([(x*scale).reshape(-1,6),np.eye(6)*np.sqrt(32.)])
            b = np.vstack([(y*scale).reshape(-1,6),np.zeros((6,6))])
            np.testing.assert_allclose(fit[j,i],np.linalg.lstsq(a,b,rcond=None)[0],atol=1.e-13)


def test_matching_equivariant_and_identical_profiles_vanish():
    rng = np.random.default_rng(20261217)
    x,y = rng.poisson(1.3,size=(2,7,128,6))
    held = rng.random(size=(7,4,128,6))
    for k,item in enumerate(y):
        held[k,3] = np.vstack([percentile(block) for block in np.split(item,4)])
    queries = [(rng.poisson(2,size=(19,6)),*rng.random(size=(2,19,6))) for i in x]
    active,shuffled = matching(x,y,held,queries)
    assert np.shape(active)==np.shape(shuffled)==(len(x),19,6,36)
    assert np.max(abs(np.subtract(active,shuffled)))>1e-4
    indices = rng.permutation(len(x))
    again,_ = matching(x[indices],y[indices],held[indices],[queries[i] for i in indices])
    np.testing.assert_allclose(again,np.array(active)[indices],atol=2e-13)
    for output in matching(x*0,y*0,held,[queries[0]]*len(x)):
        np.testing.assert_allclose(output,0.,atol=1.e-13)
