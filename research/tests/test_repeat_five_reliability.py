"""Independent checks for hierarchy, residual controls and leakage exclusions."""
import numpy as np
import pytest

from scripts.repeat_five_stack import METHODS as STACK
from scripts.repeat_five_feedback import METHODS as FEEDBACK
from scripts.repeat_five_refits import METHODS as REFITS
from scripts.repeat_five_reliability import METHODS, exclude, maps, regress, local, fits


def test_filter_both_generations_of_calibrations():
    names = ['constant','direct',*STACK,*REFITS,*FEEDBACK]
    keep = exclude(names)
    assert [names[i] for i in keep]==['constant','direct',*REFITS]
    with pytest.raises(ValueError):
        exclude(names+['constant'])
    with pytest.raises(ValueError):
        exclude(names[:-1])


def test_maps_and_anchor():
    rng = np.random.default_rng(42)
    x = rng.random((2,4,32,6,10))-.5
    x -= x.mean(2,keepdims=True)
    anchor,(raw,curves) = maps(x)
    expected = (x[...,:4].mean(-1)+x[...,4]+x[...,5]+x[...,8:].mean(-1))/4
    np.testing.assert_allclose(anchor,expected,atol=1.e-14)
    np.testing.assert_allclose(raw,x*6,atol=1.e-14)
    assert curves.shape==(*x.shape[:-1],9)
    # Cubes of scaled differences can reach thousands. Check roundoff for
    # each marker and term in its own units, independently of other columns.
    tolerance = 16*np.finfo(float).eps*np.maximum(1.,np.max(abs(curves),axis=2))
    assert np.all(abs(curves.mean(2))<=tolerance)
    np.testing.assert_allclose(curves[...,0],(6*anchor)**2-((6*anchor)**2).mean(2,keepdims=True),atol=1.e-14)


def test_all_scopes_match_augmented_least_squares():
    rng = np.random.default_rng(385)
    z = rng.normal(size=(4,4,32,6,5))
    y = rng.normal(size=(4,4,32,6,2))
    w = regress(z,y)
    assert w.shape==(4,6,5,3,2)
    for i,person,marker,lam in [(0,slice(None),slice(None),.01),(1,slice(None),4,.01),(2,2,4,.1)]:
        a = z[person,:,:,marker,:].reshape(-1,5)
        b = y[person,:,:,marker,:].reshape(-1,2)
        ref = np.linalg.lstsq(np.vstack([a,np.sqrt(lam*len(a))*np.eye(5)]),
                              np.vstack([b,np.zeros((5,2))]),rcond=None)[0]
        np.testing.assert_allclose(w[2,4,:,i],ref,rtol=0.,atol=1.e-13)


def test_query_permutation_and_separate_negative_control():
    rng = np.random.default_rng(22)
    held = rng.random((3,10,128,6))
    truth = rng.random((3,128,6))
    q = [rng.random((10,n,6)) for n in (30,32,57)]
    first = list(local(held,truth,q))
    again = list(local(held,truth,[a[:,::-1] for a in q]))
    for left,right in zip(first,again,strict=True):
        assert left.shape[1:]==(6,12)
        np.testing.assert_allclose(left,right[::-1],atol=1.e-13)
        assert np.max(abs(left[:,:,:6]-left[:,:,6:]))>1.e-6
        np.testing.assert_allclose(left.mean(0),0.,atol=1.e-13)


def test_fit_excludes_sentinels_and_uses_only_registered_columns():
    rng = np.random.default_rng(19)
    z = rng.normal(size=(410,345))
    gram = z.T@z/410
    weights = fits({'a':gram,'b':gram,'invalid':np.full_like(gram,np.nan)},'invalid')
    assert tuple(weights)==METHODS
    for name,last in [('main_only',54),('without_refits',332),('random_refits',344),
                      ('interactions',332),('reliability',338)]:
        v = weights[name]
        assert v.shape==(344,) and np.isfinite(v).all() and np.count_nonzero(v[last:])==0
        assert np.count_nonzero(v[54:324])==(270 if name=='interactions' else 0)
        assert np.count_nonzero(v[332:338])==(6 if name=='reliability' else 0)
        assert np.count_nonzero(v[338:])==(6 if name=='random_refits' else 0)
