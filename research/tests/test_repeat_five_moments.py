import numpy as np
import pytest
from scipy.stats import rankdata

from scripts.repeat_five_moments import design, discrepancy, forecasts


def example():
    rng=np.random.default_rng(39)
    return [(rng.integers(10,size=(128+n,5)),rng.integers(10,size=(128,6)),
             (rankdata(rng.random((n,6)),axis=0)-.5)/n) for n in (74,75,79)]


def test_ties_and_side_specific_centering():
    x,y,p=example()[0]
    x[:,1]=0
    pair,query=design(x)
    assert pair.shape==(128,25) and query.shape==(len(p),25)
    for h in (pair,query):
        np.testing.assert_allclose(h.mean(0),0.,atol=2.e-15)
        assert np.all(h[:,[1,6]]==0.)
    # Centering the entire visible rank vector cannot break a tie.
    np.testing.assert_allclose(pair[x[:128,2]==0,2].std(),0.,atol=2.e-15)


def test_reference_midranks_and_shift_adjustment():
    x,y,p=example()[0]
    r,q=design(x)
    b,d,e=discrepancy(r,q,y,p)
    centered=(rankdata(y,axis=0)-64.5)/127.*((len(p)-1)/len(p))
    qr=q.T@(p-.5)/len(q)
    np.testing.assert_allclose(d,r.T@centered/128.-qr,atol=1.e-14)
    np.testing.assert_allclose(b,q.T@q/len(q))
    np.testing.assert_allclose(e,d-(r.T@r/128.-b)@np.linalg.solve(b+np.eye(25)*.01,qr),atol=1.e-14)


def test_visible_moment_imbalance_cancels_for_linear_relationship():
    # One fully ordered feature, with different spread in the query rows.
    a=(np.arange(128)-63.5)/128.
    y=np.repeat(np.arange(128)[:,None],6,axis=1)
    r=np.outer(a,np.r_[1.,np.zeros(24)])
    q=r*.5
    p=.5+np.repeat(q[:,:1],6,axis=1)
    b,d,e=discrepancy(r,q,y,p)
    assert np.linalg.norm(e)<.35*np.linalg.norm(d)


def test_permutations_and_leakage():
    people=example()
    output,proof=forecasts(people)
    x,y,p=people[0]
    order=np.arange(len(p))[::-1]
    other=[(np.concatenate([x[:128],x[128:][order]]),y,p[order])]+people[1:]
    updated,_=forecasts(other)
    assert proof['equations']<1.e-10 and proof['discrepancy']<1.e-10
    for i,block in enumerate(output):
        assert block.shape==(4,len(people[i][-1]),6)
        np.testing.assert_array_equal(block[0],people[i][-1])
        np.testing.assert_allclose(block.mean(1),.5,rtol=0.,atol=1.e-12)
        np.testing.assert_allclose(block,updated[i][:,order] if i==0 else updated[i],atol=1.e-12)
    with pytest.raises(ValueError):
        forecasts([(x,np.concatenate([y,y[:1]]),p)]+people[1:])


def test_no_cross_cohort_state():
    a=example()
    first,_=forecasts(a)
    for x,y,p in example():
        forecasts([(x,y*0,p),(x,y,p)])
    second,_=forecasts(a)
    for x,y in zip(first,second):
        np.testing.assert_array_equal(x,y)


def test_sharing_and_reassignment_are_active():
    a=example()
    original,_=forecasts(a)
    x,y,p=a[0]
    changed,_=forecasts([(x,y[::-1],p)]+a[1:])
    assert np.max(abs(original[1][-1]-changed[1][-1]))>1.e-4
    np.testing.assert_array_equal(original[1][0],changed[1][0])
    assert np.max(abs(original[1][-1]-original[1][2]))>1.e-4
