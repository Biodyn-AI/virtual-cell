"""Cross-check inverse kinetics and storage using independent small examples."""
import numpy as np
from scipy.integrate import quad
from scipy.special import softmax
from scipy.stats import multivariate_normal
from scipy import sparse
import pytest

from test_systems_site_cell import small
from vhcell.systems_elongation import (
    body_positions, observe, condition, mature, occupancy, proteins, covariance, rotate)


def test_lag_applies_before_interpolation_and_ignores_masked_gaps():
    a = dict(start=0,end=50000,strand='+',early_body=[[2000,4000],[6000,8000]],distal=[])
    b = dict(start=100,end=50100,strand='-',early_body=[[42100,44100],[46100,48100]],distal=[])
    x = body_positions(['A','B','C'],{'A':a,'B':b})
    np.testing.assert_array_equal(x[0],x[1])
    np.testing.assert_array_equal(x[0,0],[2400,3200,6000,6800,7600])
    assert not x[2].any()
    clock = np.array([0.,20.,40.,60.,120.,240.])
    op = observe(clock,x,2000.)
    assert op.shape==(3,11,6)
    np.testing.assert_allclose(op[0]@clock,[12,36,17.4,57.4,20,60,10,20,30,60,120])
    np.testing.assert_allclose(observe(clock,x,np.inf)[1]@clock,[12,36,20,60,20,60,10,20,30,60,120])


def test_inference_matches_explicit_gaussian_evidence():
    times = np.array([0,5,10])
    mean = np.array([[0.,-.1,.1],[0.,.4,.2]])
    operator = np.broadcast_to(np.array([[0.,.5,.5],[0.,1.,0.]]),(2,2,3))
    y = np.array([[.9,.8],[np.nan,np.nan]])
    noise = np.broadcast_to(np.array([[.13,.05],[.05,.17]]),(2,2,2))
    got,prob = condition(mean,covariance(times),operator,y,noise,'elongation')
    h = operator[0]
    scores,curves = [],[]
    for w,s in [(.9,.12),(.1,.8)]:
        k = covariance(times)*s**2
        v = h@k@h.T+noise[0]
        scores.append(np.log(w)+multivariate_normal.logpdf(y[0],h@mean[0],v))
        curves.append(mean[0]+k@h.T@np.linalg.solve(v,y[0]-h@mean[0]))
    np.testing.assert_allclose(got[0],softmax(scores)@curves)
    np.testing.assert_allclose(prob,[softmax(scores)[1],.1])
    np.testing.assert_allclose(got[1],mean[1])
    np.testing.assert_array_equal(got[:,0],0.)


def test_missing_observation_drops_correlated_noise():
    op = np.array([[[0.,1.],[0.,2.]]])
    y = np.array([[.2,np.nan]])
    noise = np.array([[[.3,.15],[.15,.2]]])
    m = np.zeros((1,2))
    k = covariance(np.array([0.,10.]))
    expected = condition(m,k,op[:,:1],y[:,:1],noise[:,:1,:1],'large')
    got = condition(m,k,op,y,noise,'large')
    np.testing.assert_allclose(got[0],expected[0])


def test_mature_analytic_convolution_independent_quadrature():
    knots = np.array([0.,3.,5.,12.])
    values = np.array([[1.,4.,.2,1.],[1.,.5,2.,4.]])
    delays = np.array([2.,8.])
    rates = np.array([.03,.15])
    x = mature(knots,values,delays,rates,knots)
    for j in range(2):
        for i,t in enumerate(knots):
            a = max(0,t-delays[j])
            expected = 1.+quad(lambda u:rates[j]*np.exp(-rates[j]*(a-u))*
                                (np.interp(u,knots,values[j])-1),0,a,points=knots[knots<a])[0]
            assert x[i,j]==pytest.approx(expected,abs=1.e-11)


def test_occupancy_mass_and_protein_equilibrium():
    net,_,_,_,links = small()
    rest = np.ones((3,len(net.q)))
    b,f = occupancy(net,rest)
    np.testing.assert_allclose(b,rest)
    np.testing.assert_allclose(f,.25)
    p,x = proteins(net,links,b,np.array([0.,5.,10.]),False)
    np.testing.assert_allclose(p,rest)
    np.testing.assert_allclose(x,0.,atol=1.e-12)
    high = rest.copy()
    high[1,5] = 5.
    b,f = occupancy(net,high)
    assert f[1]<.25
    np.testing.assert_allclose(f+.75*(b@net.w),1.,atol=1.e-12)
    p,x = proteins(net,links,b,np.array([0.,5.,10.]),False)
    no,_ = proteins(net,links,b,np.array([0.,5.,10.]),True)
    assert x[-1].max()>0 and no[-1,5]>p[-1,5]


def test_constant_synthesis_ramp_exact_and_decoupled():
    net,_,_,_,_ = small()
    ts = np.array([0.,2.,9.])
    values = 1+ts[:,None]*np.ones((3,len(net.q)))
    out,_ = proteins(net,sparse.csr_matrix((len(net.q),len(net.q))),values,ts,True)
    np.testing.assert_allclose(out[-1],1+9+np.expm1(-9*net.s)/net.s,atol=1.e-12)


def test_shuffle_preserves_missing_patterns_and_is_deterministic():
    x = np.arange(60.).reshape(20,3)
    x[:8,1] = np.nan
    ids = rotate(x)
    np.testing.assert_array_equal(ids,rotate(x))
    np.testing.assert_array_equal(np.isnan(x),np.isnan(x[ids]))
    assert set(ids)==set(range(20)) and any(ids!=np.arange(20))
