"""1018. Compare against direct constrained fits and test the exclusion boundaries."""
import numpy as np
import pytest
from scipy.optimize import minimize

from scripts import systems_citrate_reallocation as m
from scripts import systems_citrate_reallocation_score as score


def sample():
    rng = np.random.default_rng(42)
    d = np.repeat(np.arange(7),[1,2,2,2,3,1,1])
    n = len(d)
    m = rng.uniform(.03,.20,n)
    bank = rng.dirichlet(np.ones(6),(n,6))*m[:,None,None]
    response = rng.dirichlet(np.ones(6),n)*m[:,None]
    return rng,d,bank,response


def test_weights_match_direct_constrained_minimum():
    rng = np.random.default_rng(121)
    x = rng.normal(size=(8,4))*.4
    q = rng.normal(size=4)*.3
    u = np.arange(1,9,dtype=float)/36
    def objective(w):
        return .5*np.linalg.norm(w@x-q)**2 + .20*(w@np.log(w/u))
    optimum = minimize(objective,u,bounds=[(1.e-14,1)]*len(x),method='SLSQP',
                       constraints={'type':'eq','fun':lambda w:w.sum()-1},
                       options={'ftol':1.e-13})
    w = m.balance(x,q,u)
    assert optimum.success and w.min()>0 and abs(w.sum()-1)<1.e-12
    np.testing.assert_allclose(w,optimum.x,atol=1.e-6)
    np.testing.assert_allclose(m.balance(x,u@x,u),u,atol=1.e-11)
    np.testing.assert_allclose(m.balance(x+3.,q+3.,u),w,atol=1.e-10)
    np.testing.assert_allclose(m.balance(x*0,q,u),u,atol=1.e-11)


def test_constrained_medians_against_direct_risk_minimization():
    rng = np.random.default_rng(963)
    for square in (True,False):
        for i in range(6):
            a = rng.dirichlet(np.ones(6))
            a[-1] = 0.
            a /= a.sum()
            e = rng.normal(size=(8,6))*.15
            e[:,i] -= .25
            b = np.maximum(.001,abs(e).mean(0))
            w = rng.dirichlet(np.ones(8))
            def objective(x):
                z = abs(e-x)
                if square:
                    loss = .5*z*z/b
                else:
                    c = .25*b
                    loss = np.where(z<=c,.5*(z*z/c+c),z)
                return (w@loss).sum()+.25*np.sum(x*x/b)
            optimum = minimize(objective,np.zeros(6),method='SLSQP',bounds=[(-v,1.) for v in a],
                               constraints={'type':'eq','fun':lambda x:x.sum()},
                               options={'ftol':1.e-13})
            change = m.allocate(a,e,b,w,square)
            assert optimum.success and abs(change.sum())<1.e-12 and min(a+change)>=-1.e-12
            np.testing.assert_allclose(optimum.x,change,atol=1.e-6)
            assert objective(change)<=optimum.fun+1.e-11
    np.testing.assert_allclose(m.allocate(a,0.*e,b,w,False),np.zeros(6),atol=1.e-12)


def test_deleted_person_does_not_influence_own_prediction_in_fixed_nested_bank():
    rng,d,bank,y = sample()
    affected = d==4
    pred = m.deleted(d,bank,y)
    y[affected] = np.roll(y[affected],1,axis=1)
    shifted = m.deleted(d,bank,y)
    np.testing.assert_array_equal(pred[affected],shifted[affected])
    assert abs(pred-shifted).max()>.0001
    np.testing.assert_allclose(pred.sum(1),1.,atol=1.e-12)


def test_held_mask_mass_and_pooled_projection():
    rng,d,bank,y = sample()
    held = d==4
    mass = y.sum(1)
    nested = bank.copy()
    nested[held] = np.nan
    bank[~held] = np.nan
    y[held] = np.nan
    inputs = rng.normal(size=(len(d),15))
    out,x,w,anchors,check = m.fit(d,held,nested,bank,y,inputs)
    assert out.shape==x.shape==(8,3,6)
    assert w.shape==(3,3,9)
    assert anchors.shape==(9,6)
    np.testing.assert_allclose(w.sum(2),np.ones((3,3)),atol=1.e-12)
    assert out.min()>=0 and np.abs(out.sum(2)-mass[held]).max()<1.e-12
    np.testing.assert_allclose(out,check[None]+mass[held,None]*x,atol=1.e-12)
    np.testing.assert_allclose(x[1],np.tile(x[1,0],(3,1)),atol=1.e-12)
    assert np.max(np.ptp(x[-1],axis=0))>.0001
    y[held] = 1.
    with pytest.raises(ValueError):
        m.fit(d,held,nested,bank,y,inputs)


def test_new_references_and_nomination():
    assert len(set(score.REFERENCES))==25
    assert score.REFERENCES[-2:]==['innovations1011','innovations1011/unrestricted']
    assert len(m.NAMES)==len(set(m.NAMES))==8
    assert m.NAMES[-1]=='reallocation1018'
    assert m.MODES[:4]==('unbalanced','pooled','mean','displaced')
