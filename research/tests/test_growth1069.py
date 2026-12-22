from itertools import product
import numpy as np
from scipy.optimize import linprog
from scripts import growth1069 as study


def exact(groups,w):
    # Tiny independent epigraph LP on explicit Cartesian vertices.
    p = np.column_stack([sum(cols) for cols in product(*(a.T for a in groups))])
    n,m = p.shape
    return linprog(np.r_[np.zeros(m),w],
                   np.block([[p,-np.eye(n)],[-p,-np.eye(n)]]),np.zeros(2*n),
                   np.r_[np.ones(m),np.zeros(n)][None,:],[1]).fun


def test_brackets_lp_and_certifies_each_sign():
    rng = np.random.default_rng(1069)
    groups = [rng.normal(size=(11,k)) for k in (3,2,4)]
    groups[0][0] += 100
    w = rng.dirichlet(np.ones(11),size=4)
    floor,ceil,signs,mix = study.bracket(groups,w,256)
    for i,wi in enumerate(w):
        opt = exact(groups,wi)
        assert floor[i]-1e-10 <= opt <= ceil[i]+1e-10
        assert ceil[i]-floor[i] < .05
        assert np.max(abs(signs[i].astype(float)))<=127
        dot = signs[i]*wi/127.
        np.testing.assert_allclose(floor[i],sum((dot@x).min() for x in groups))
        np.testing.assert_allclose(ceil[i],wi@abs(np.column_stack(groups)@mix[i]))


def test_same_sign_and_missing_wells():
    groups = [np.array([[2.,4.],[-7.,-4.]]),np.zeros((2,2)),np.zeros((2,1))]
    a,b,_,_ = study.bracket(groups,np.eye(2),16)
    np.testing.assert_allclose(a,[2.,4.])
    np.testing.assert_allclose(b,[2.,4.],atol=1.e-10)


def test_passing_ceiling_is_inconclusive_and_omissions_are_mandatory():
    z = np.array([3.,3.,5.,4.,5.])
    assert not study.describe(z,2)['excluded']
    z[1] = -1.
    assert study.describe(z,2)['excluded']
    z[1],z[2] = 4.,-10.
    assert study.describe(z,2)['excluded']
