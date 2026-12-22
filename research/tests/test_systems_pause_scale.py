"""1023. Artificial examples with sign reversals, ties, unequal sites and empty samples."""
import numpy as np
from scripts import systems_pause_scale as study


def test_geometry_and_multipliers():
    x = np.array([[0.,0.,0.],[1.,2.,3.],[1.,-3.,0.]])
    y = 2.*x
    g = study.geometry(x,y,[0,1,2])
    assert g['multiplier']==2. and g['explained']==1. and g['squared_change']==24.
    assert g['per_gene_residual']==g['per_clock_residual']==0.
    variable = x*np.array([3.,2.,1.])
    q = study.geometry(x,variable,[0,1,2])
    assert q['per_gene_residual']==0. and q['per_clock_residual']>0.
    assert study.geometry(x,-x,[0,1,2])['multiplier']==0.
    assert study.geometry(x,x,[0,1,2])['explained'] is None
    assert study.geometry(0.*x,x,[0,1,2])['multiplier']==0.


def test_weighted_median_against_every_distinct_nonnegative_breakpoint():
    rng = np.random.default_rng(16)
    for n in (1,9,47):
        p = rng.integers(-4,5,n).astype(float)
        p[0] = 0.
        y = rng.normal(3.,7.,n)
        groups = rng.integers(0,8,n)
        u = rng.integers(0,5,(39,8)).astype(float)
        a,b = study.oracle(p,y,groups,u)
        candidates = np.unique(np.r_[0.,np.maximum(0.,y[p!=0.]/p[p!=0.])])
        for i,row in enumerate(u):
            w = row[groups]
            value = np.abs(y-candidates[:,None]*p)@w
            np.testing.assert_allclose(b[i],min(value),atol=1.e-10)
            np.testing.assert_allclose(b[i],w@abs(y-a[i]*p),atol=1.e-10)
    p = np.array([1.,-1.,0.])
    y = np.array([2.,-7.,11.])
    w = np.array([[1.,1.,1.],[0.,0.,1.],[1.,4.,.1]])
    x,loss = study.oracle(p,y,np.arange(3),w)
    np.testing.assert_allclose(x,[2.,0.,7.])
    np.testing.assert_allclose(loss,[16.,11.,6.1])


def test_row_weighting_and_skipped_chromosome_draws():
    n = np.array([[0,1,3],[2,1,0]])
    freqs = np.array([[1,1,1],[0,0,1],[0,1,1],[1,1,0],[1,1,2]])
    use,w = study.weights(n,freqs)
    np.testing.assert_array_equal(use,[True,False,True,True,True])
    np.testing.assert_allclose(w[0],[1/8,1/8,1/8,1/6,1/6,1/6])
    np.testing.assert_allclose(w[1],[0.,1/8,1/8,0.,.5,.5])
    np.testing.assert_allclose(w[-1],[1/14,1/14,1/7,1/6,1/6,1/3])


def test_equal_series_across_clocks_and_missing_clock():
    x = np.array([[0,0,1,2],[0,1,0,0],[2.,4.,1.,7.],[1.,3.,1.,-3.],[2.,4.,1.,-1.]])
    z = np.array([[0,0,0],[0,1,2],[3.,5.,4.],[1.,0.,4.],[2.,2.,5.]])
    freq = study.frequencies(3,256)
    overall = study.estimate([x,z],None,2.,freq)
    assert overall['counts']==[4,3]
    np.testing.assert_allclose(overall['loss']['old'],np.mean([3.,7./3.]),atol=1.e-13,rtol=0.)
    assert abs(overall['contrasts']['raw']['gain']-(np.mean([3.,7./3.])-np.mean([2.,5./3.])))<1.e-13
    at1 = study.estimate([x,z],1,2.,freq)
    assert at1['counts']==[1,0] and at1['loss']['old']==0.
    assert at1['empty']>0 and at1['contrasts']['raw']['gain_pct'] is None
    assert study.estimate([x,z],4,2.,freq)=={'counts':[0,0]}


def naive(p,y,groups,u):
    ratios = np.divide(y,p,out=np.zeros_like(y),where=p!=0.)
    ix = np.argsort(ratios)
    q = np.zeros((2,len(u)))
    for i,row in enumerate(u):
        w = row[groups]
        mass = np.cumsum((abs(p)*w)[ix])
        if mass[-1]>0.:
            q[0,i] = max(0.,ratios[ix[np.searchsorted(mass,.5*mass[-1])]])
        q[1,i] = w@abs(y-q[0,i]*p)
    return q


def test_all_resampled_minima_match_scalar_solver():
    rng = np.random.default_rng(16)
    n = 900
    p = rng.normal(size=n)
    p[::9] = 0.
    y = rng.normal(size=n)+p
    g = rng.integers(0,14,n)
    u = rng.uniform(size=(329,14))
    u[::6,::3] = 0.
    actual = study.oracle(p,y,g,u)
    expected = naive(p,y,g,u)
    np.testing.assert_allclose(actual,expected,rtol=0.,atol=2.e-11)
