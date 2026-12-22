import numpy as np
import pytest
from scripts import systems_cd4_dependence as dep


def test_reassign_preserves_person_and_joint_relationship():
    rng = np.random.default_rng(763)
    blocks = [np.arange(n)[:,None]+100*i+1000*np.arange(18) for i,n in enumerate([8,13])]
    x = np.vstack(blocks)
    index = dep.reassign([8,13],rng)
    assert np.all(index!=np.arange(len(x)))
    assert np.array_equal(np.sort(index[:8]),np.arange(8))
    assert np.array_equal(np.sort(index[8:]),np.arange(8,21))
    z = dep.swap(x,index,(0,5))
    np.testing.assert_equal(z[:,[0,5,6,11,12,17]],x[index][:,[0,5,6,11,12,17]])
    np.testing.assert_equal(z[:,1:5],x[:,1:5])
    np.testing.assert_equal(x,np.vstack(blocks))


def test_grid_weighting_agrees_with_conditional_midrank_at_ties():
    x = np.array([0.,0.,1.,2.,3.])
    z = np.array([-1.,-1.,0.,.5,2.])
    odds = np.arange(25).reshape(5,5)/2-6.
    y = dep.summarize(x,x,z,odds)
    for i,v in enumerate(x):
        weight = np.exp(odds[i].clip(-5.,5.))
        weight /= weight.sum()
        mu = x@weight
        expected = [mu,v-mu,np.sqrt(weight@((x-mu)**2)),sum(
            w*(float(p<v)+.5*float(p==v)) for w,p in zip(weight,x,strict=True)),weight@z]
        np.testing.assert_allclose(y[i],expected,atol=1.e-12)
    equal = dep.summarize(x,x,z,np.zeros_like(odds))
    np.testing.assert_allclose(equal[:,3],[.2,.2,.5,.7,.9])
    fixed = dep.summarize(x*0,x*0,z,odds)
    np.testing.assert_allclose(fixed[:,3],.5)


def test_no_held_person_in_training_and_invalid_overlap_fails():
    for k in range(3):
        train,test = dep.split(17,k)
        assert not set(test)&set(train)
        assert sorted([*test,*train])==list(range(17))
    with pytest.raises(ValueError):
        dep.fit_mask([None]*8,[0,1],[1,2],(0,),23)


def test_constant_score_recovers_the_correct_grid_and_order():
    class Constant:
        def decision_function(self,x):
            return np.zeros(len(x))
    x = np.tile(np.arange(32)[:,None],(1,6))
    v = dep.visible(x)
    w = dep.grid(Constant(),v,0)
    np.testing.assert_allclose(w[:,0],v[1::2,0].mean())
    np.testing.assert_allclose(w[:,1],v[:,0]-v[1::2,0].mean())
    np.testing.assert_allclose(w,dep.grid(Constant(),v[::-1],0)[::-1])
