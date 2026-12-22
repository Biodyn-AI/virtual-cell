import numpy as np
import pytest

from scripts import repeat_citrate_boundaries as model
from scripts import repeat_citrate_redistribution as base


def example():
    rng = np.random.default_rng(26)
    d = np.repeat(np.arange(7), [1,2,1,1,3,1,2])
    mass = rng.uniform(.03, .4, len(d))
    x = rng.dirichlet(np.ones(6), size=(len(d),6))*mass[:,None,None]
    y = rng.dirichlet(np.ones(6), len(d))*mass[:,None]
    return d,x,y,x[:2].copy()


def test_literal_changes_at_all_five_cuts():
    rng = np.random.default_rng(40)
    v = rng.normal(size=(5,5,7))
    slopes = rng.normal(size=(5,7))
    changes = (v*slopes).sum(2)
    fitted = model.design(v, 'joint')@slopes.ravel()
    expected = np.diff(np.pad(changes, ((0,0),(1,1))), axis=1)
    np.testing.assert_allclose(fitted,expected,atol=1.e-13)
    for k in range(5):
        edge = np.zeros_like(slopes)
        edge[k] = slopes[k]
        other = np.delete(model.design(v,'joint')@edge.ravel(), [k,k+1], axis=1)
        np.testing.assert_array_equal(other, 0.)


def test_shared_and_restricted_coefficients_agree_with_full_mapping():
    rng = np.random.default_rng(63)
    v = rng.normal(size=(12,5,7))
    c = rng.normal(size=7)
    a = model.design(v, 'shared')@c
    b = model.design(v, 'joint')@np.tile(c,5)
    np.testing.assert_allclose(a,b,atol=1.e-13)
    bias = model.design(v,'bias')@np.full(5,c[-1])
    other = model.design(v,'no_bias')@np.tile(c[:-1],5)
    np.testing.assert_allclose(b,bias+other,atol=1.e-13)


def test_held_mass_and_prior_identity():
    d,x,y,h = example()
    p,stats = model.forecast(d,x,y,h)
    assert p.shape==(8,2,6) and p.min()>=0 and len(set(model.NAMES))==8
    np.testing.assert_allclose(p.sum(2),np.broadcast_to(h[:,0].sum(1),(8,2)),atol=1.e-12)
    prior,info=base.forecast(x,x[:,0].sum(1),d,y,h,h[:,0].sum(1))
    np.testing.assert_array_equal(stats['anchor'],info['anchor'])
    np.testing.assert_array_equal(stats['baseline'],prior[base.NAMES.index('redistribute/diagonal')])
    assert stats['replay']<1.e-7 and stats['gradient']<2.e-10


def test_receiving_specimens_and_training_donors_can_be_reordered():
    d,x,y,h = example()
    p,_ = model.forecast(d,x,y,h)
    q,_ = model.forecast(d[::-1],x[::-1],y[::-1],h[::-1])
    choose = [i for i,k in enumerate(model.ARMS) if k!='rotated']
    np.testing.assert_allclose(p[choose],q[choose,::-1],rtol=0.,atol=1.e-10)


def test_correct_unanimous_input_and_zero_residual():
    d,x,y,h = example()
    x = np.repeat(y[:,None,:],6,1)
    h = x[:2]
    p,_ = model.forecast(d,x,y,h)
    np.testing.assert_allclose(p,np.broadcast_to(y[:2],p.shape),atol=1.e-12)


def test_reject_inconsistent_measured_mass():
    d,x,y,h = example()
    h[0,2] *= 2
    with pytest.raises(ValueError):
        model.forecast(d,x,y,h)


def test_verify_stationary_point_with_weak_regularization():
    # The independent BFGS implementation lost precision in this synthetic case.
    rng = np.random.default_rng(42)
    for _ in range(294):
        v = rng.normal(size=(36,5,7))*.16
        v[:,:,:6] -= v[:,:,:6].mean(2,keepdims=True)
        v[:,:,6] = .5
        x = model.design(v,'weak')
        y = rng.normal(size=(len(v),6))
        y -= y.mean(1,keepdims=True)
        w = rng.dirichlet(np.ones(len(v)))
    b,_,_ = base.solve_fit(x,y,w,.0625,False,False)
    assert model.check_stationary(x,y,w,.0625,False,b)<1.e-7
    with pytest.raises(ArithmeticError):
        model.check_stationary(x,y,w,.0625,False,b+.00001)


def test_second_solver_changes_only_the_certificate(monkeypatch):
    x = model.design(np.random.default_rng(44).normal(size=(10,5,7)), 'weak')
    y = np.random.default_rng(48).normal(size=(10,6))
    original = base.solve_fit
    def precision_failure(x,y,w,penalty,square,verify):
        if verify:
            raise ArithmeticError('Independent objective mismatch')
        return original(x,y,w,penalty,square,False)
    monkeypatch.setattr(base,'solve_fit',precision_failure)
    for square in (True,False):
        args = x,y,np.full(10,.1),.0625,square
        b,g,err,solver = model.checked_fit(*args)
        np.testing.assert_array_equal(b,original(*args,False)[0])
        assert g<2.e-10 and err<1.e-7 and solver=='lm'
