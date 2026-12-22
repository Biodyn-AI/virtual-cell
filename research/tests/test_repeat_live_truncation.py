import numpy as np
import pytest
from scripts import repeat_live_truncation as a


def test_restriction_matches_explicitly_shortened_rows():
    age=np.array([0,2,2,4,4,5])
    mass=np.array([1.,2.,3.,5.,4.,1.])
    density=np.bincount(age,weights=mass,minlength=8)/mass.sum()
    # Enumerate every allowed truncation for each source history.
    short=[(d,g,w) for g,w in zip(age,mass) for d in range(g+1)]
    matrix=np.tile(density,(8,1))
    seen,active=a.restrict(matrix,np.arange(8))
    np.testing.assert_array_equal(active,[1,1,1,1,1,1,0,0])
    for d in range(6):
        actual=np.zeros(8)
        for t,g,w in short:
            if t==d:
                actual[g]+=w
        np.testing.assert_allclose(seen[d],actual/actual.sum())
    np.testing.assert_allclose(seen[6:],matrix[6:])


def test_log_odds_and_validity():
    p=np.array([0.,.20,.50,.80,1.])
    q=a.adjust(p,np.array([4.,-np.log(3),np.log(2),np.log(9),-6.]))
    np.testing.assert_allclose(q,[0.,1/13,2/3,16/17,1.])
    np.testing.assert_array_equal(a.adjust(p,np.zeros(5)),p)


def test_rotations_never_cross_image_or_eligibility():
    field=np.array([2,1,2,1,2,2,2,1])
    hour=np.array([48,48,48,48,48,50,50,50])
    active=np.array([True,True,False,True,True,True,True,True])
    ix=a.rotation(field,hour,active)
    np.testing.assert_array_equal(ix,[4,3,2,1,0,6,5,7])


def test_hazards_and_morphology():
    x=np.arange(80,dtype=float).reshape(2,40)
    v=a.visible(x)
    x[:,[0,1,2,3,4,5,6,7,8,9,10,11,15,16,30,31,32,33,34,35,36,37,38,39]]=500
    np.testing.assert_array_equal(a.visible(x),v)
    np.testing.assert_array_equal(a.duration(np.array([2.,3.5,4.,9.,28.,35.,70.])),[0,0,1,2,7,7,7])


def test_held_inputs_unchanged_and_unsupported_age():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(500,40))
    x[:,0]=16
    x[:,1]=rng.integers(2,16,500)
    x[:,2]=rng.integers(0,2,500)
    x[0,2]=0
    y=rng.binomial(1,.1,500)
    m=a.fit(x,y)
    assert m['age'].n_jobs==1
    assert len(m['age'].estimators_)==96
    q=x[:60].copy()
    q[:,0]=48
    q[0,1]=35
    p=np.linspace(0.01,.5,len(q))
    f=np.arange(len(q))%2
    pred,post,direct,err=a.predict(m,q,f,p)
    assert err<1.e-12
    assert len(a.NAMES)==11 and a.NAMES[-1]=='truncated_age'
    assert pred.shape==(60,11) and post.shape==(60,8)
    np.testing.assert_allclose(post.sum(1),1)
    assert pred[0,-1]==p[0] and np.isfinite(pred).all()
    np.testing.assert_array_equal(pred[q[:,2]==1],np.tile(p[q[:,2]==1,None],(1,11)))
    q[:,[3,4,5,6,7,8,9,10,11,15,16,30,31,32,33,34,35,36,37,38,39]]=100.
    np.testing.assert_array_equal(pred,a.predict(m,q,f,p)[0])
    with pytest.raises(ValueError):
        a.fit(q,y[:60])


def test_rare_source_class():
    x=np.ones((250,40))
    x[:,0]=8
    x[:,1]=6
    x[:140,2]=0
    m=a.fit(x,np.zeros(len(x)))
    x[:,0]=48
    p=np.full(250,.2)
    pred,post,_,_=a.predict(m,x,np.ones(250),p)
    assert np.isfinite(pred).all()
    np.testing.assert_allclose(pred[:,-1],p)
    np.testing.assert_array_equal(post[:,1],np.ones(250))
