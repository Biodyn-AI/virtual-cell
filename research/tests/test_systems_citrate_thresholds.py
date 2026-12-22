"""1009. Test signed costs, complete donor exclusion and exact constrained allocation."""
import numpy as np
from scipy.optimize import linprog
import pytest

from scripts import systems_citrate_thresholds as m
from scripts import systems_citrate_thresholds_score as score


def test_holdout_weight_matrix_matches_direct_deletions_and_no_leverage_from_zero_rows():
    x = np.random.default_rng(16).normal(size=(7,5))
    K = x@x.T+1.
    actual = m.coefficients(K)
    for i,weights in enumerate(actual):
        selected = np.arange(6)
        if i:
            selected = np.delete(selected,i-1)
            assert weights[i-1]==0.
        expected = np.linalg.solve(K[np.ix_(selected,selected)]+np.eye(len(selected)),K[selected,-1])
        np.testing.assert_allclose(weights[selected],expected,atol=1.e-12)
    z = m.coefficients(np.ones((6,6)))
    np.testing.assert_allclose(z[0],1/6)
    np.testing.assert_allclose(z[1:].sum(1),4/5)


def test_piecewise_costs_are_mean_slopes_and_monotone_after_fitting():
    rng = np.random.default_rng(101)
    err = rng.uniform(-.1,.1,size=(10,6))
    edges = np.r_[-m.POS[:0:-1],m.POS]
    slopes = m.slopes(err,False)
    np.testing.assert_allclose(slopes@np.diff(edges),-2*err,atol=1.e-13)
    np.testing.assert_equal(m.slopes(err,True),np.where(err[:,:,None]<=(edges[1:]+edges[:-1])/2,1.,-1.))
    raw = rng.normal(size=(5,6,24))
    raw[0] = slopes[0]
    projected = m.monotone(raw)
    assert np.max(abs(projected))<=1. and np.min(np.diff(projected,axis=2))>=-1.e-14
    np.testing.assert_allclose(projected[0],slopes[0],atol=1.e-12)
    expected = m.envelope(projected)
    assert expected.shape==(2,6,12)
    assert np.all(expected[:,:,1:]>=expected[:,:,:-1])
    assert np.min(expected[0,:,0]+expected[1,:,0])>=-1.e-12


def test_common_transfer_respects_every_tumor_and_never_uses_zero_gain():
    cost = np.ones((2,6,12))
    cost[0,0] = -.7
    cost[1,2] = .2
    cost[1,3] = .7
    shares = np.array([[.4,.1,.2,.3,0.,0.],[.3,.25,.1,.15,.2,0.]])
    changed = m.allocate(cost,shares)
    np.testing.assert_allclose(changed,[.1,0.,-.1,0.,0.,0.],atol=1.e-13)
    np.testing.assert_allclose(m.allocate(cost,shares[:1]),2*changed,atol=1.e-13)
    np.testing.assert_equal(m.allocate(cost*0.,shares),np.zeros(6))
    assert np.abs(changed.sum())<1.e-13


def test_primal_allocation_agrees_with_linear_program_and_permutation():
    rng = np.random.default_rng(21)
    for n in (1,4,8):
        shares = rng.dirichlet(np.ones(6),n)
        err = rng.uniform(-.4,.4,(3,6))
        arr = m.envelope(m.slopes(err,False))
        x = m.allocate(arr,shares)
        np.testing.assert_allclose(x,m.allocate(arr,shares[::-1]),atol=1.e-12)
        cap = np.stack([(1.-shares).min(0),shares.min(0)])
        def lengths(thresholds):
            return np.diff(np.minimum(thresholds[...,None],m.POS),axis=2)
        limits = lengths(cap)
        objective = (arr*lengths(np.array([x.clip(0),(-x).clip(0)]))).sum()
        solution = linprog(arr.flatten(),A_eq=np.repeat([1.,-1.],72)[None],b_eq=[0.],
                           bounds=np.column_stack([np.zeros(144),limits.flatten()]),
                           options={'threads':1})
        assert solution.success
        np.testing.assert_allclose(objective,solution.fun,atol=1.e-11)


def test_fit_invariance_to_order_and_exclusion_of_receiving_answers():
    rng = np.random.default_rng(91)
    d = np.repeat(np.arange(6),2)
    n = len(d)
    mss = rng.uniform(.05,.4,n)
    held = d==1
    bank = rng.dirichlet(np.ones(6),(n,6))*mss[:,None,None]
    nested = bank.copy()
    nested[held] = np.nan
    y = rng.dirichlet(np.ones(6),n)*mss[:,None]
    y[held] = np.nan
    z = rng.normal(size=(n,9))
    r = rng.normal(size=(n,6))
    order = rng.permutation(n)
    out,a,c,delta = m.fit(held,d,nested,bank,y,z,r)
    assert out.shape==delta.shape==(8,2,6) and c.shape==(8,2,6,12)
    np.testing.assert_allclose(out.sum(2),np.tile(mss[held],(8,1)),atol=1.e-12)
    np.testing.assert_allclose(delta[-1,0],delta[-1,1],atol=1.e-12)
    np.testing.assert_allclose(out[-1],a+mss[held,None]*delta[-1],atol=1.e-12)
    np.testing.assert_allclose(c[3],c[-1])
    assert np.all(c[-1]>=c[0]-1.e-10)
    bank[~held] = np.nan
    check = m.fit(*[v[order] for v in (held,d,nested,bank,y,z,r)])
    back = np.argsort(order[held[order]])
    np.testing.assert_allclose(check[0][:,back],out,atol=1.e-10)
    np.testing.assert_allclose(check[2],c,atol=1.e-10)
    y[held] = bank[held,0]
    with pytest.raises(ValueError):
        m.fit(held,d,nested,bank,y,z,r)


def test_priors_and_diagnosis_include_every_person():
    assert len(score.REFERENCES)==21 and score.REFERENCES[-1]=='disagreement1004/rotated'
    d = np.array([3,5,3])
    start = np.zeros((3,6))
    err = np.zeros((3,8,6))
    err[0,-1,:2] = [.1,-.1]
    W = np.array([[.5,.5],[0.,1.],[1.,0.],[.5,.5]])
    outcome = score.diagnostic(d,err,start,W,[],np.zeros((8,3,6)))
    rec = outcome['full']['wrong']
    np.testing.assert_allclose(rec['point'],.025)
    np.testing.assert_allclose(rec['omissions'],[0.,.05])
