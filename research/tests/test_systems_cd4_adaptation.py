import numpy as np
import pytest

from scripts import systems_cd4_adaptation as m


def example():
    rng = np.random.default_rng(16)
    names = m.prior.model.NAMES+m.inputs.PUBLIC+m.prior.dpt.METHODS
    x = rng.poisson(4.,(128,6))
    q = rng.poisson(3.,(90,6))
    p = rng.random((len(q),len(names)))
    e = rng.random((len(q),6))
    y = rng.poisson(3.,128)
    local = rng.random((len(q),5))
    dep = rng.random((len(q),37))
    return names,p,e,x,q,y,local,dep


def test_diagnostic_has_no_path_into_any_feature_and_ablations_work():
    items = example()
    names,p,e,x,q,y,local,dep = items
    original = m.channels(*items)
    p[:,names.index(m.prior.DIAGNOSTIC)] = np.nan
    check = m.channels(*items)
    for a,b in zip(original,check,strict=True):
        np.testing.assert_equal(a,b)
        assert np.isfinite(b).all()
    for mode in ('absent','odds'):
        a,b = m.design(original,mode)
        if mode=='absent':
            np.testing.assert_equal(a,m.design(m.channels(*items[:-1],-dep),mode)[0])
        np.testing.assert_equal(m.design(original,'absent')[1],b)
    skipped = m.design(check,'no_local')
    for a,b in zip(skipped,m.design(m.channels(*items[:-2],-local,dep),'no_local'),strict=True):
        np.testing.assert_equal(a,b)
    raw,cross = m.design(original,'full')
    shifted,other = m.design(original,'shifted')
    np.testing.assert_allclose(np.roll(raw[:,-37:],1,axis=0),shifted[:,-37:])
    assert raw.shape==shifted.shape and cross.shape==other.shape
    assert np.max(abs(cross-other))>1.e-3


def test_registered_order_and_rejection_of_held_outcomes():
    train,test = m.previous.split(1)
    with pytest.raises(ValueError):
        m.learn({},train,test,{s:None for s in train+test})
    assert len(set(m.NAMES))==7 and m.NAMES[-1]=='dependence910'


def test_correct_participant_weight_and_no_duplicate_labs():
    w = m.weight(np.array([2,10,15]))
    np.testing.assert_allclose([w[:2].sum(),w[2:10].sum(),w[10:].sum()],1./3)
    with pytest.raises(ValueError):
        m.weight(np.array([2,2,15]))
