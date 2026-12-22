import numpy as np
import pytest
from scipy.special import softmax
from scipy.stats import multivariate_normal
from repeat_drug_predictive_width import hill_predictive_moments, interval_score


def test_mixture_matches_direct_joint_normal_conditioning():
    hs = np.array([[[.95,.8,.55,.3,.04],[.7,.6,.51,.42,.3]]])
    visible = np.array([[.9,.76,.25,.06]])
    scales=(.05,.2)
    raw=[]
    for h in hs[0]:
        design=np.column_stack([1-h,h]);mu=design @ [0.,1.]
        for s in scales:
            cov=design @ np.diag([.65**2,.13**2]) @ design.T+np.eye(5)*s**2
            idx=[0,1,3,4];block=cov[np.ix_(idx,idx)]
            logw=multivariate_normal.logpdf(visible[0],mean=mu[idx],cov=block)
            m=mu[2]+cov[2,idx] @ np.linalg.solve(block,visible[0]-mu[idx])
            v=cov[2,2]-cov[2,idx] @ np.linalg.solve(block,cov[idx,2])
            raw.append((logw,m,v,s**2))
    arr=np.array(raw);w=softmax(arr[:,0]);m=w@arr[:,1]
    expected=[m,(w@(arr[:,2]+(arr[:,1]-m)**2))**.5,(w@arr[:,3])**.5]
    np.testing.assert_allclose(hill_predictive_moments(hs,visible,scales)[0],expected,atol=2e-13)


def test_weighted_interval_score_is_proper_at_observation_and_penalizes_misses():
    y=np.array([.5,.75])
    q=np.tile(y[:,None],(1,5))
    np.testing.assert_equal(interval_score(y,q),[0,0])
    np.testing.assert_allclose(interval_score(y,q+.1),.1)
    with pytest.raises(ValueError):
        interval_score(y,q-np.arange(5))


def test_invalid_noise_or_incomplete_wells_rejected():
    with pytest.raises(ValueError):
        hill_predictive_moments(np.ones((1,1,5)),np.array([[.2,np.nan,.3,.4]]))
    with pytest.raises(ValueError):
        hill_predictive_moments(np.ones((1,1,5)),np.ones((1,4)),(0,))
