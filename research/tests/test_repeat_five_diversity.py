import numpy as np
import pytest
from scripts.repeat_five_diversity import SOURCES,PAIRS,METHODS,features,moments,fit,predict,original
from scripts import repeat_five_slopes as old


def example(seed,n=31):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(n,6,127))*.05
    forecasts={}
    for k in SOURCES:
        v=rng.uniform(-.17,.17,(n,6))
        forecasts[k]=.5+v-v.mean(0)
    return x,forecasts,rng.random((n,6))


def test_signed_alignment_magnitude_and_reassignment():
    x,p,_=example(72)
    design=features(x,p)
    assert len(SOURCES)==len(set(SOURCES))==20 and len(PAIRS)==6
    assert design.shape==(31,6,183)
    np.testing.assert_array_equal(design[:,:,:127],x)
    for i,k in enumerate(SOURCES):
        np.testing.assert_allclose(design[:,:,127+i],p[k]-.5)
    for i,(l,r,u,v) in enumerate(PAIRS):
        d=p[l]-p[r]
        e=p[u]-p[v]
        alignment=2*d*e/(d*d+e*e+.0004)
        assert np.max(abs(alignment))<=1.
        for j,a in enumerate((alignment,abs(alignment),np.roll(alignment,1,axis=0))):
            start=147+12*j+2*i
            for k,change in enumerate((d,e)):
                expected=a*change
                expected-=expected.mean(0)
                np.testing.assert_allclose(design[:,:,start+k],expected,atol=2.e-15,rtol=0.)


def test_ties_and_missing_inputs():
    x,p,y=example(9)
    for k in p:p[k][:]=.5
    np.testing.assert_array_equal(features(x,p)[:,:,127:],0.)
    with pytest.raises(ValueError):moments(x,y)
    p[SOURCES[0]][0,0]=.8
    with pytest.raises(ValueError):features(x,p)
    p.pop(SOURCES[0])
    with pytest.raises(ValueError):features(x,p)


def study(seed):
    x,p,y=example(seed)
    design=features(x,p)
    gram=moments(design,y)
    np.testing.assert_allclose(original(gram),old.moments(x,y),atol=1.e-14,rtol=0.)
    return design,gram


def test_nested_system_and_unseen_study():
    z,grams=zip(*(study(i) for i in range(4)))
    panels=dict(enumerate(grams))
    w,checks=fit(panels,0)
    assert list(checks)==list(METHODS) and max(checks.values())<1.e-10
    assert w.shape==(8,6,183)
    contaminated=panels|{0:np.full_like(grams[0],np.nan)}
    np.testing.assert_array_equal(w,fit(contaminated,0)[0])
    np.testing.assert_array_equal(w,fit({i:grams[i] for i in (1,2,3)},None)[0])
    with pytest.raises(ValueError):fit(contaminated,1)
    np.testing.assert_array_equal(w[0,:,147:],0.)
    np.testing.assert_array_equal(w[3,:,:127],0.)
    np.testing.assert_allclose(w[4],np.repeat(w[4,:1],6,axis=0),atol=1.e-14)
    np.testing.assert_array_equal(w[-1,:,159:],0.)
    pred=predict(z[0],w)
    assert pred.shape==(8,31,6) and 0<=pred.min()<=pred.max()<=1
    np.testing.assert_allclose(pred.mean(1),.5,atol=1.e-12)


def test_linear_control_exactly_matches_restricted_regression():
    panels={i:study(i)[1] for i in range(4)}
    w,_=fit(panels,0)
    use=np.r_[old.BASE,127:147]
    cols=np.r_[use,183]
    blocks=np.stack([panels[i][:,cols,:][:,:,cols] for i in range(1,4)])
    b,a,_=old.nested(blocks,np.r_[old.PENALTY[old.BASE],np.full(20,.00001)],16,64)
    np.testing.assert_allclose(w[0][:,use],b+a,atol=1.e-12,rtol=0.)
