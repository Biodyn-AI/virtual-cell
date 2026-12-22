import numpy as np
import pytest
from scripts.repeat_nci_limit import envelope, optimize, bounds, certificate, describe


def test_envelope_and_weighted_error_sources():
    r=np.array([[2.,7.,6.],[-5.,-1.,-9.],[3.,-4.,-1.],[0.,0.,0.]])
    w=np.array([.1,.2,.3,.4])
    np.testing.assert_array_equal(envelope(r),[2.,1.,0.,0.])
    summary=describe(r,w)
    assert summary['above_n']==summary['below_n']==1 and summary['within_n']==2
    assert summary['above_weight']==.1 and summary['below_weight']==.2
    assert summary['above_loss']==.2 and summary['below_loss']==.2


def test_two_forecasts_against_all_breakpoints_and_each_resampling_bound():
    rng=np.random.default_rng(42)
    for n in (1,9,47):
        r=rng.normal(size=(n,2))*20.
        w=rng.dirichlet(np.ones(n))
        knots=np.r_[0.,1.,(-r[:,0]/(r[:,1]-r[:,0])).clip(0.,1.)]
        errors=np.abs(r@np.stack([1.-knots,knots]))
        chosen,dual=optimize(r,w)
        best=(w@errors).min()
        low,high=certificate(r,w,chosen,dual)
        assert abs(low-best)<1.e-8 and abs(high-best)<1.e-8
        resampled=np.vstack([w,np.eye(n),rng.dirichlet(np.ones(n),32)])
        lo,hi=bounds(r,w,chosen,dual,np.abs(r[:,0]),resampled)
        expected=(resampled@errors).min(1)
        assert np.all(lo<=expected+1.e-11) and np.all(expected<=hi+1.e-11)
        assert np.all(hi<=resampled@np.abs(r[:,0])+1.e-12)


def test_degenerate_solutions_and_scaling():
    for r in (np.zeros((4,4)),np.ones((4,3)),np.full((4,25),-80.),
              np.array([[-1.,4.,4.],[1.,-4.,-4.],[-2.,8.,8.],[20.,-80.,-80.]])):
        w=np.array([.1,.2,.3,.4])
        chosen,dual=optimize(r,w)
        lo,hi=certificate(r,w,chosen,dual)
        assert abs(hi-lo)<1.e-8 and abs(lo-w@envelope(r))<1.e-8
        scaled=optimize(r,w/22)
        low,high=certificate(r,w/22,*scaled)
        assert abs(high*22-hi)<1.e-8 and abs(low*22-lo)<1.e-8


def test_invalid_certificates_are_rejected():
    r=np.eye(2)
    for weights in (np.zeros(2),np.array([np.nan,1.]),np.array([.5,-.5])):
        with pytest.raises(ValueError):optimize(r,weights)
    for mix,u in (([0.,1.],[1.,0.]),([.1,.2],[0.,0.]),([-.1,1.1],[0.,0.])):
        with pytest.raises(ValueError):certificate(r,np.array([.5,.5]),np.array(mix),np.array(u))
    with pytest.raises(ValueError):optimize(np.array([[np.inf]]),np.ones(1))


def test_restricted_fit_has_the_same_full_certificate_as_the_dense_program():
    from scripts.repeat_nci_limit import restricted
    rng=np.random.default_rng(413)
    for r in (rng.normal(size=(90,36)),rng.normal(size=(8,36)),np.tile(np.arange(36),(60,1))):
        w=rng.dirichlet(np.ones(len(r)))
        direct=certificate(r,w,*optimize(r,w))
        mix,u,counts=restricted(r,w,initial=3)
        assert np.allclose(direct,certificate(r,w,mix,u),atol=1.e-7,rtol=0.)
        assert counts[0]==3 and all(a<b for a,b in zip(counts,counts[1:]))
        if len(r)==90:assert len(counts)>1
