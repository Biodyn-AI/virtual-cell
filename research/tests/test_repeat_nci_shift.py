"""Calibration drift and residual-fit tests on artificial growth panels."""
import numpy as np
import pytest
from scipy.optimize import check_grad
from scripts.repeat_nci_shift import design, objective, transport, solve


def test_strata_and_symmetry():
    x = np.array([[[100.,110.,100.],[80.,90.,90.]],
                  [[80.,90.,80.],[100.,120.,90.]],
                  [[120.,130.,131.],[130.,130.,118.]]])
    names = ['common_stack','neural_direct','neural_nci','mean_neural','mean_boosting','nci']
    bank = {k:np.full(3,5.*i) for i,k in enumerate(names)}
    y,z,group = design(x,bank)
    np.testing.assert_array_equal(group,[0,3,4])
    np.testing.assert_allclose(y,[0.,3.75,7.5])
    other = design(x[::-1,::-1],{k:v[::-1] for k,v in bank.items()})
    for a,b in zip((y,z,group),other):
        np.testing.assert_array_equal(a,b[::-1])
    assert z.shape==(3,21)
    assert design(x,bank,'shift_linear')[1].shape==(3,7)
    assert design(x,bank,'shift_reduced')[1].shape==(3,9)
    with pytest.raises(ValueError):
        design(x[:,:1],bank)


def test_pair_weights_and_transport():
    old = np.array([0,0,1,2])
    pairs = np.array(['a','a','b','c'])
    w,r = transport(old,pairs,old,pairs)
    np.testing.assert_allclose(w,[1./6,1./6,1./3,1./3])
    np.testing.assert_array_equal(r,1.)
    weights,ratio = transport(old,pairs,np.array([1,1]),np.array(['x','y']))
    assert weights[2]>.95
    np.testing.assert_allclose(ratio[:3],np.array([.01,1.01,.01])/(1./3+.01))
    with pytest.raises(ValueError):
        transport(old,pairs,np.array([6]),np.array(['x']))


def test_solvers():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500,16))
    y = rng.normal(size=len(x))*8.+x@np.arange(x.shape[1])
    w = rng.uniform(.002,.003,len(x))
    w /= w.sum()
    args = (x,y,w,2.)
    error = check_grad(lambda v: objective(v,*args)[0],lambda v: objective(v,*args)[1],
                       np.ones(x.shape[1]),epsilon=1.e-6)
    assert error<1.e-5
    coefficients,gap = solve(*args)
    assert gap<1.e-6 and np.max(abs(objective(coefficients,*args)[1]))<1.e-7
    with pytest.raises(ValueError):
        solve(x,y,w*0.,2.)
