import numpy as np
import pytest
from scipy.special import expit,logit
from scripts.repeat_live_alarm import design,fit,forecasts,METHODS


def packet():
    field=np.zeros(12)
    hours=np.repeat([32,34,36,38],3)
    link=np.arange(12)-3
    link[:3]=-1
    risk=np.array([[.1,.2],[.2,.3],[.3,.1],[.3,.3],[.1,.1],[.2,.2]]*2)
    return field,hours,link,risk


def test_joint_rise_and_clock_reset():
    x,wrong,p=design(*packet())
    np.testing.assert_allclose(x[3,7:11],[4/3,2/3,2/3,0])
    np.testing.assert_allclose(x[4,7:11],[-2/3,-4/3,0,2/3])
    np.testing.assert_array_equal(x[[0,1,2,6,7,8],6:],0.)
    np.testing.assert_array_equal(x[:,:7],wrong[:,:7])
    assert not np.array_equal(x[3:6,7:],wrong[3:6,7:])
    np.testing.assert_allclose(p,packet()[-1].mean(1))


def test_ties_and_availability():
    f,h,link,risk=packet()
    link[3:5]=-1
    risk[:3,1]=.5
    x,wrong,_=design(f,h,link,risk)
    np.testing.assert_array_equal(x[:3,4],0.)
    np.testing.assert_array_equal(x[3:5,6:],0.)
    np.testing.assert_array_equal(x[5],wrong[5])


def test_reject_incompatible_link():
    f,h,link,risk=packet()
    for k in (3,6,9):
        bad=link.copy()
        bad[k]=k+1
        with pytest.raises(ValueError):design(f,h,bad,risk)
    f[0]=1
    with pytest.raises(ValueError):design(f,h,link,risk)


def test_weighted_score_equation():
    f,h,link,risk=packet()
    x,_,p=design(f,h,link,risk)
    f[[0,1,2]]=1
    y=np.arange(12)%3==0
    beta,error=fit(x,p,y,f,64.,True)
    wt=p*(1-p)/np.array([np.sum(f==g) for g in f])
    residual=expit(logit(p)+x@beta)-y
    np.testing.assert_allclose(64*beta+x.T@(wt*len(p)/wt.sum()*residual),0.,atol=1.e-8)
    assert error<1.e-8


def test_issue_uses_early_responses_only():
    f,h,link,risk=packet()
    y=np.array([0,0,1,0,0,0],bool)
    preds,info=forecasts(f,h,link,risk,y)
    assert preds.shape==(6,len(METHODS)) and METHODS[-1]=='alarm_joint'
    assert np.all((preds>0)&(preds<1))
    np.testing.assert_allclose(preds[:3,-2],preds[:3,-1],atol=1.e-14)
    assert info['fit_rows']==len(y) and info['maximum_gap']<1.e-8
    with pytest.raises(ValueError):forecasts(f,h,link,risk,np.r_[y,True])
