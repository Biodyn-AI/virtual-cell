"""Exact low-order examples with ties and synthetic nested-fold checks."""
import numpy as np
import pytest
from scipy.integrate import quad
from itertools import permutations
from scripts import repeat_percentile_marker_fit as m
from scripts.repeat_percentile_deploy import estimate


def artificial():
    rng=np.random.default_rng(515)
    people={}
    held=rng.uniform(size=(3,4,128,6))
    for j in range(3):
        y=rng.poisson(1.7,(128,6))
        held[j,3]=np.vstack([m.percentile(block) for block in np.split(y,4)])
        people[str(j)]=dict(x=rng.poisson(2.,(128,6)),y=y,query=rng.integers(1,8,(50,6)),
                            ids=np.arange(128,178),ref=np.arange(128),
                            forecasts=rng.uniform(size=(71,50,6)),labels=np.array(m.BASE))
    return people,held


def test_tied_moments_and_exact_grid():
    # The bins of width one third cut across the original tied count intervals.
    values=np.array([0,0,0,1,1,2,2,8])
    slot=np.array([.1875,.1875,.1875,.5,.5,.75,.75,.9375])
    slope,bend,grid=m.moments(values,3)
    np.testing.assert_allclose(grid,np.repeat(slot,3).reshape(3,8).mean(1))
    u=lambda x:slot[min(7,int(8*x))]
    for scale,poly,got in [(12,lambda x:x-.5,slope+1),(5,lambda x:6*x*x-6*x+1,bend)]:
        expected=scale*quad(lambda x:u(x)*poly(x),0,1,points=np.arange(1,8)/8)[0]
        np.testing.assert_allclose(expected,got,atol=1.e-14)
    slope,bend,grid=m.moments(np.zeros(128,int),9)
    assert slope==-1 and bend==0
    np.testing.assert_allclose(grid,.5)


def test_tied_projection_by_enumeration():
    q=np.array([.9,.45,.43,.12,.19,.91])
    grid=np.array([.25,.25,.25,.65,.65,.95])
    p=m.envelope(q,grid)
    v=np.array(list(permutations(grid)))
    assert np.min(np.cumsum(np.sort(p)-grid)) > -1.e-12
    np.testing.assert_allclose(p.mean(),grid.mean())
    # Optimality over the convex hull follows by checking all vertices.
    assert np.max((v-p)@(q-p)) < 1.e-12


def test_partial_pooling_closed_form():
    # One unit-energy direction, response scales [0,...,5]. The equations give
    # b=(target-a)/2 and a=mean(target)/1.5 in the joint model.
    g=np.zeros((6,12,12))
    t=np.arange(6.)
    g[:,1,1]=1.
    g[:,0,0]=t*t
    g[:,0,1]=g[:,1,0]=-t
    theta=m.fit(g)
    assert theta.shape==(6,6,11)
    np.testing.assert_allclose(theta[0,:,0],t.mean()/1.25)
    np.testing.assert_allclose(theta[1,:,0],t/2)
    np.testing.assert_allclose(theta[-1,:,0],(t+t.mean()/1.5)/2)
    np.testing.assert_array_equal(theta[-1,:,1:],0.)
    np.testing.assert_array_equal(theta[4],0.)
    np.testing.assert_array_equal(m.fit(np.zeros_like(g)),0.)


def test_rotation_is_matched_and_disjoint():
    rng=np.random.default_rng(591)
    x=rng.normal(size=(80,6,193))
    y=rng.poisson([.2,.3,.8,1.,2.,4.],size=(128,6))
    w=np.r_[np.ones(71)/71,np.zeros(122)]
    p,d=m.directions(x,w,y)
    q,e=m.directions(x,w,np.roll(y,1,axis=1))
    np.testing.assert_array_equal(p,q)
    np.testing.assert_array_equal(d[:,:,:5],e[:,:,:5])
    np.testing.assert_allclose(d[:,:,8:],e[:,:,5:8])
    np.testing.assert_allclose(d.mean(0),0.,atol=1.e-12)
    truth=rng.random(p.shape)
    residual=np.dstack((p-truth,d))
    gram=m.products(p,d,truth)
    for j in range(6):
        np.testing.assert_allclose(gram[j],residual[:,j].T@residual[:,j]/80,atol=1.e-12)
    weights=m.fit(gram)
    np.testing.assert_array_equal(weights[2,:,5:],0.)
    np.testing.assert_array_equal(weights[3,:,5:8],0.)
    np.testing.assert_array_equal(weights[4,:,:5],0.)
    np.testing.assert_array_equal(weights[-1,:,8:],0.)


def test_deploy_suppresses_missing_or_extra_fields():
    people,held=artificial()
    packets=[dict(d,held=h[[0,2]]) for d,h in zip(people.values(),held,strict=True)]
    w=np.r_[np.ones(71)/71,np.zeros(122)]
    theta=np.zeros((6,8))
    np.testing.assert_allclose(m.predict(packets,w,theta),estimate(packets,w),atol=1.e-12)
    theta[:,5:]=.1
    out=m.predict(packets,w,theta)
    np.testing.assert_allclose(np.mean(out,axis=1),.5,atol=1.e-12)
    with pytest.raises(ValueError):
        m.predict(packets,w,theta[:-1])
    packets[0]['truth']=0
    with pytest.raises(ValueError):
        m.predict(packets,w,theta)
