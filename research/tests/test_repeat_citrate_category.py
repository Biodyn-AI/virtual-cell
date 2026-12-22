"""Small known paired effects, donor isolation, normalization and source alignment."""
import numpy as np
import pytest
import scripts.repeat_citrate_category as c


def panel():
    d=np.repeat(np.arange(6),3)
    k=np.tile([True,False,True],6)
    rng=np.random.default_rng(42)
    x=rng.random((len(d),19))
    mass=rng.uniform(.1,.8,len(x))
    basis=rng.dirichlet(np.ones(6),size=(len(x),2))
    truth=rng.dirichlet(np.ones(6),size=len(x))
    return x,d,k,mass,basis,truth


def test_paired_contrast_and_shrinkage():
    d=np.array([0,0,0,1,1,2])
    role=np.array([True,True,False,False,True,False])
    v=np.array([1.,3.,1.,0.,3.,-4.])
    residual=np.column_stack([v,-v])
    state=c.contrast(residual,d,role,np.full(6,1./6))
    # Person differences are [1,-1] and [3,-3]. Variance of the mean has trace 2.
    np.testing.assert_array_equal(state['paired'],[2.,-2.])
    np.testing.assert_array_equal(state['unpaired'],[3.5,-3.5])
    assert state['people']==2 and state['variance']==2.
    assert state['strength']==pytest.approx(2/6*8/10)
    assert state['prevalence']==pytest.approx(.5)
    assert c.contrast(residual,np.arange(len(d)),role,np.full(6,1./6))['strength']==0.


def test_conditional_baseline_and_test_outcome_isolation():
    from scripts.repeat_citrate_closure import forecast
    x,d,k,m,basis,y=panel()
    held=d==3
    expected,_=forecast(x,y,basis,m,d,held,h=.06)
    hidden=y.copy()
    hidden[held]=np.nan
    got,state=c.paired_fit(x,d,k,m,basis,held,hidden)
    np.testing.assert_allclose(got['unpooled'],expected,rtol=0.,atol=1.e-11)
    assert len(got)==9 and 0.<state['strength']<1.
    hidden[held]=123.
    checked,_=c.paired_fit(x,d,k,m,basis,held,hidden)
    for name,p in got.items():
        np.testing.assert_array_equal(checked[name],p)
        np.testing.assert_allclose(p.sum(1),1.,atol=1.e-12)
        assert np.min(p)>=0.


def test_exclude_whole_donor_and_held_role_invariance():
    x,d,k,m,basis,y=panel()
    held=d==4
    first,state=c.paired_fit(x,d,k,m,basis,held,y)
    k[held]=~k[held]
    second,next_state=c.paired_fit(x,d,k,m,basis,held,y)
    assert next_state==state
    np.testing.assert_array_equal(first['unpooled'],second['unpooled'])
    assert not np.array_equal(first['paired_role'],second['paired_role'])
    held[0]=True
    with pytest.raises(ValueError):
        c.paired_fit(x,d,k,m,basis,held,y)


def test_source_rows_are_reordered_and_checked():
    names=['a','b']
    ids=np.array([7,3,11])
    d=np.array([2,5,4])
    source=dict(ids=ids,donors=d,methods=np.array(names),singles=np.arange(42).reshape(3,2,7))
    labels,chosen=c.align(source,np.array([11,7]),np.array([4,2]))
    assert labels==names
    np.testing.assert_array_equal(chosen,source['singles'][[2,0]])
    with pytest.raises((AssertionError,ValueError)):
        c.align(source,np.array([11]),np.array([2]))


def test_unbounded_paired_projection_is_renormalized():
    x,d,k,m,basis,y=panel()
    held=d==3
    output,_=c.paired_fit(x,d,k,m,basis,held,y)
    for key,estimate in output.items():
        assert estimate.shape==(3,6)
        np.testing.assert_allclose(estimate.sum(1),1.)
