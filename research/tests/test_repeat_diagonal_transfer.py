import numpy as np
import pytest
from scripts import repeat_diagonal_transfer as c


def test_endpoint_strength_and_bounds():
    x=np.array([[100,100,100,100],[100,50,5,0],[90,50,5,10.]])
    u=np.array([[100],[99],[15.]])
    arms=c.expand(x,u)
    np.testing.assert_array_equal(arms,[[100,100,100,100,92,100,100],[99,100,97,100,97,99,99],
                                          [15,15,15,15,15,15,15]])
    x[0,0]=110
    arms=c.expand(x,u)
    np.testing.assert_array_equal(arms[0],[100,100,100,100,100,101,99])
    np.testing.assert_array_equal(arms[1],[99,101,97,99,99,99,99])
    np.testing.assert_array_equal(c.expand(x[::-1],u[::-1])[::-1],arms)
    assert c.expand(x,u,omit='zero').shape==(3,5)


def test_weights():
    w=c.balance(['x','x','x','y'],['a','b','b','c'])
    np.testing.assert_allclose(w,[.25,.125,.125,.5])


def test_minimax_matches_exact_design():
    x=np.array([[0,10],[0,10]],float)
    y=np.array([0.,10.])
    costs=np.eye(2)/[2.,3.]
    out=c.solve(x,y,costs)
    # 10t/2 and 10(1-t)/3 meet at t=.4.
    np.testing.assert_allclose(out['weights'],[.6,.4],atol=1.e-9)
    assert out['lower']<=2.<=out['upper'] and out['upper']-out['lower']<1.e-7


def test_l1_matches_brute_two_predictor_and_exact_fit():
    rng=np.random.default_rng(374)
    for i in range(5):
        x=rng.random((8,2))
        y=rng.random(8)
        prior=np.array([.65,.35])
        penalty=i/20
        out=c.solve(x,y,np.ones((1,8))/8,penalty,prior)
        candidates=np.clip(np.r_[0.,1.,.65,(y-x[:,1])/(x[:,0]-x[:,1])],0,1)
        best=min(np.mean(abs(x@np.array([t,1.-t])-y))+2*penalty*abs(t-.65) for t in candidates)
        assert out['lower']<=best<=out['upper'] and out['upper']-out['lower']<1.e-7
    z=c.solve(x,x[:,0],np.ones((1,8))/8)
    assert z['upper']<1.e-8 and z['lower']<=0.


def test_shared_endpoint_fit():
    x=np.array([[100,95,88,77],[100,100,100,100],[125,110,90,75],[80,40,20,0.]])
    p=np.repeat(np.array([90.,98.,106.,25.])[:,None],14,axis=1)
    sites=np.array(['a','a','b','b'])
    fit=c.fit(x,np.array([87.,93.,110.,22.]),p,sites,np.array(['1','2','3','4']))
    assert len(fit)==10 and list(fit)[-1]=='endpoint_calibration'
    for k,item in fit.items():
        pred=c.apply(item,x[:2],p[:2])
        assert np.isfinite(pred).all() and pred.max()<=100.
        np.testing.assert_allclose(c.apply(item,x[1::-1],p[1::-1]),pred[::-1])
