import numpy as np
import pytest
from scripts.repeat_five_ordinal_fit import fit,predict,moments,original,features,METHODS
from scripts.repeat_percentile_projection import project


def test_separate_methods_and_omissions():
    rng=np.random.default_rng(42)
    grams={}
    for site in 'ABC':
        rank=np.stack([project(rng.random((52,6))) for _ in range(4)])
        x=features(rng.normal(size=(52,6,127)),rank)
        y=rng.random((52,6))
        g=moments(x,y)
        grams[site]=g
        test=np.concatenate([x[:,:,:127],y[:,:,None]-.5],axis=2).transpose(1,0,2).copy()
        np.testing.assert_allclose(original(g),test.transpose(0,2,1)@test/52,atol=1.e-14)
    theta,gap=fit(grams,'C')
    assert set(gap)==set(METHODS[-4:]) and max(gap.values())<1.e-10
    for i in range(4):
        assert np.count_nonzero(theta[i,:,127:])==6 and np.count_nonzero(theta[i,:,127+i])==6
    grams['C'][:]=np.nan
    np.testing.assert_array_equal(theta,fit(grams,'C')[0])
    out=predict(x,theta)
    assert out.shape==(8,52,6)
    np.testing.assert_allclose(out[:4],rank,atol=1.e-14)
    np.testing.assert_allclose(out.mean(1),.5,atol=1.e-13)


def test_require_four_complete_estimates():
    with pytest.raises(ValueError):features(np.zeros((8,6,127)),np.ones((4,8,6)))
    with pytest.raises(ValueError):features(np.zeros((8,6,127)),np.full((3,8,6),.5))
