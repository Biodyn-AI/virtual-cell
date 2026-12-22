"""Static and continuous-time checks for the growth transfer model."""
import numpy as np
import pandas as pd
from scipy import sparse
from scripts import systems_growth_transfer as m


def example():
    return pd.DataFrame(dict(line=['X','Y','X','X','Z','Z'],pair=['AB']*6,
             first=list('AABAAB'),second=list('BBABBA'),dose_a=[1,1,2,1,1,2],
             dose_b=[2,2,1,2,2,1],a1=[50.,-5.,75.,20.,0.,5.],b1=[70.,0.,40.,110.,5.,4.],
             date=['01/02/2012','01/05/2012','02/20/2012','01/10/2012','01/02/2012','01/02/2012']))


def test_time_prior_matches_dense_covariance():
    penalty = np.array([4.,4.,4.,12.,12.])
    gap = np.array([0.,5.,30.,0.,1.])
    covariance = np.zeros((5,5))
    for j,k in [(0,3),(3,5)]:
        day = gap[j:k].cumsum()
        covariance[j:k,j:k] = np.exp(-abs(day[:,None]-day)/45.)/penalty[j]
    expected = np.linalg.inv(covariance)
    np.testing.assert_allclose(m.precision(penalty,gap,False).toarray(),expected,atol=2.e-12)
    np.testing.assert_allclose(m.precision(penalty,gap,True).toarray(),np.diag(penalty))


def test_coding_and_forward_cycle():
    idx,val,penalty,gap,perm = m.design(example(),np.full(6,65.))
    assert idx.shape==val.shape==(6,10) and len(perm)==len(gap)==len(penalty)
    np.testing.assert_array_equal(np.sort(perm),np.arange(len(perm)))
    np.testing.assert_array_equal(perm[idx[[0,3,2],4]],idx[[3,2,0],4])
    assert idx[0,2]==idx[2,3] and idx[0,1]==idx[2,1]
    assert idx[4,8]==idx[5,9]
    np.testing.assert_allclose(val[0,2:4],[.7,.5])
    np.testing.assert_allclose(val[1,2:4],[.15,.15])
    np.testing.assert_allclose(val[:,5],0.)


def test_all_robust_steps_against_direct_solve():
    rng = np.random.default_rng(940)
    x = rng.normal(size=(90,15))
    w = rng.uniform(6,40,90)
    q = np.diag(np.arange(1.,16.))
    y = rng.normal(size=90)*20
    y[-1] = 1000.
    coef = m.fit(sparse.csr_matrix(x),sparse.csr_matrix(q),y,w)
    error = np.zeros(len(x))
    for row in coef:
        weight = (10./w)**2/(1.+(error/(1.5*w))**2)**.5
        a = x.T*weight
        solved = np.linalg.solve(a@x+q,a@y)
        np.testing.assert_allclose(row,solved,rtol=0.,atol=2.e-7)
        error = y-x@solved


def test_empty_history_and_invariance_to_query_offset():
    rows = example()
    q = np.tile([5.,10.,25.],(6,1))
    q[-1] = 0.
    y = np.array([90.,30.,80.,-5.])
    start = np.array([11.,12.])
    old = q.copy()
    for delta in [0.,100.]:
        bank,params = m.transfer(rows,y,q,np.array([0,1,0,0,2,-1]),start+delta)
        assert bank.shape==(5,2,11) and params.shape[:2]==(4,4)
        assert bank[-1,-1,9]==20.
        np.testing.assert_allclose(bank[0,:,:7][:,3:],0.)
        np.testing.assert_array_equal(old,q)
        if delta:
            np.testing.assert_array_equal(params,prev)
            np.testing.assert_array_equal(bank[:,:,:8],first[:,:,:8])
        first,prev = bank,params
