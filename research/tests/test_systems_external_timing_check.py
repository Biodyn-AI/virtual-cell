"""Independent arithmetic and resampling checks for external timing."""
import numpy as np
from scripts import systems_external_timing_check as review
from scripts import systems_external_timing as ext


def test_independent_response_integral_at_three_lifetimes():
    rng=np.random.default_rng(42)
    m=rng.normal(size=16)
    f=rng.uniform(-.3,1.4,(16,3))
    loc=np.log2(rng.uniform(200,1500,16))
    sd=rng.uniform(0.,.6,16)
    values=np.exp2(np.column_stack((np.zeros(16),m[:,None]*f,m)))
    expected=sum(w*ext.accumulate(values,np.exp2(loc+j*sd*np.sqrt(3)))
                 for w,j in [(2/3,0),(1/6,-1),(1/6,1)])
    np.testing.assert_allclose(review.integral(m,f,loc,sd),np.log2(expected),rtol=0.,atol=1.e-12)


def test_tied_and_reselected_alternatives():
    errors=np.array([[.4,.4,.4,.4],[0.,0.,1.,1.],[1.,1.,0.,0.],[1.,1.,0.,0.]])
    report=review.inference(["context","a","b","c"],np.array(["1","2","3","4"]),errors,2048)
    assert np.isclose(report["best"]["gain"],.1)
    assert np.isclose(report["best"]["omissions"][0],1/3.-.4)
    draws=np.random.default_rng(736).integers(4,size=(2048,4))
    alternative=errors[1:,draws].mean(2).min(0)
    np.testing.assert_allclose(report["best"]["interval_97_5"],
                               np.quantile(alternative-.4,[.0125,.9875]),atol=1.e-14)


def test_nominal_fraction_scalar_reference():
    rng=np.random.default_rng(22)
    a,b=[rng.standard_normal((200,3,4)) for i in [0,1]]
    b[:40]=a[:40]
    b[-10:]=np.nan
    x=rng.normal(size=200)
    x[:8]=np.nan
    groups=np.arange(200)%8
    chrom=(np.arange(200)%3).astype(str)
    expected=ext.context([a,b],ext.standard(x),groups,chrom)[0]["context"]
    np.testing.assert_allclose(review.scalar([a,b],x,groups),expected,rtol=0.,atol=1.e-12)
