from itertools import product
import numpy as np
import pytest
from scripts import systems_citrate_auxiliary as model


def test_delete_and_convolve_agree_with_position_enumeration():
    a,b = np.array([[.4,.15,.25,.2]]),np.array([[.5,.1,.2,.1,.1]])
    raw = np.zeros(7)
    for i,j,drop in product(range(4),range(5),range(3)):
        raw[i+j-int(drop<i)] += a[0,i]*b[0,j]/3.
    np.testing.assert_allclose(model.condense(a,b)[0],raw[1:]/raw[1:].sum(),atol=1.e-14)
    np.testing.assert_array_equal(model.condense(np.eye(4)[:1],np.eye(5)[:1]),np.zeros((1,6)))


def test_no_information_in_missing_profiles_or_across_people():
    d = np.array([3,3,3,8,8,8])
    rows = np.array([1,2,5])
    x = np.arange(36.).reshape(6,6)
    mask = np.array([True,True,False,True,True,True])
    valid = np.array([True,True,True,True,False,True])
    same,diff = model.paired(x,mask&valid,d,rows)
    np.testing.assert_array_equal(same,[x[1],np.zeros(6),x[5]])
    np.testing.assert_array_equal(diff,[x[1]-x[0],np.zeros(6),x[5]-x[3]])
    mask[0] = False
    np.testing.assert_array_equal(model.paired(x,mask&valid,d,rows)[1][0],np.zeros(6))


def fixture():
    rng = np.random.default_rng(886)
    d = np.repeat(np.arange(6),3)
    k = np.arange(18)%3!=0
    q = lambda n:rng.dirichlet(np.ones(n),18)
    raw = {'pg':q(4),'succinate':q(5),'akg':q(6)}
    m = np.linspace(.1,.4,18)
    x = np.column_stack([q(4),q(5),1.-m])
    y = q(6)*m[:,None]
    refs = y.copy()
    refs[k] = np.nan
    args = x,q(6),(q(4),q(5),q(6)),raw,d,k,np.flatnonzero(k),refs
    h = d[k]==0
    outer = rng.dirichlet(np.ones(6),size=(12,6))*m[k,None,None]
    nested = outer.copy()
    nested[h] = np.nan
    y[k&(d==0)] = np.nan
    return args,d[k],nested,outer,y[k],h


def test_projection_and_exclusion_boundary():
    args,d,nested,outer,y,h = fixture()
    context = model.inputs(*args)
    assert np.isfinite(context[1]).all()
    for a,b in context[0].values():
        np.testing.assert_allclose(a.sum(1),0.,atol=1.e-14)
        np.testing.assert_allclose(b.sum(1),0.,atol=1.e-14)
    pred,info = model.fit(d,nested,outer,y,h,context)
    assert info['replay']<1.e-7 and info['gradient']<1.e-8
    assert pred.shape==(10,2,6) and np.isfinite(pred).all() and pred.min()>=0.
    np.testing.assert_allclose(pred.sum(2),np.tile(outer[h,0].sum(1),(10,1)))
    outer[~h] = np.nan
    np.testing.assert_allclose(model.fit(d,nested,outer,y,h,context)[0],pred,atol=1.e-13)
    for leak in (True,False):
        a,b = nested.copy(),y.copy()
        if leak:
            a[h] = 0.
        else:
            b[h] = 0.
        with pytest.raises(ValueError):
            model.fit(d,a,outer,b,h,context)
    args[-1][1] = 1.
    with pytest.raises(ValueError):
        model.inputs(*args)


def test_reading_failures():
    assert model.clean([.7,.1,.1,.1],4,1.)[0]==pytest.approx(.7)
    for raw in [[1.,None,0.,0.],[True,0.,0.,0.],[.6,0.,.1,.1]]:
        np.testing.assert_array_equal(model.clean(raw,4,1.),[1.,0.,0.,0.])
