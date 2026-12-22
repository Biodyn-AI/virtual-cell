import numpy as np
import pytest

from scripts import repeat_citrate_common as model
from scripts import repeat_citrate_redistribution as base


def example():
    rng = np.random.default_rng(26)
    d = np.repeat(np.arange(7), [1,2,1,1,3,1,2])
    mass = rng.uniform(.03, .4, len(d))
    x = rng.dirichlet(np.ones(6), size=(len(d),6))*mass[:,None,None]
    y = rng.dirichlet(np.ones(6), len(d))*mass[:,None]
    return d,x,y,x[:2].copy()


def test_within_and_between_are_centered_with_donor_weights():
    d,x,y,q=example()
    z=(x/x.sum(2,keepdims=True)).mean(1)
    means=np.array([z[d==i].mean(0) for i in np.unique(d)])
    center=means.mean(0)
    scale=np.sqrt(np.mean([np.mean(np.sum((z[d==i]-center)**2,axis=1)) for i in np.unique(d)]))
    b,w=model.effects(z,d,center,scale)
    np.testing.assert_allclose(b, (means[d]-center)/scale, atol=1.e-13)
    np.testing.assert_allclose(w, (z-means[d])/scale, atol=1.e-13)
    assert not np.any(w[0])
    for person in np.unique(d):
        np.testing.assert_allclose(w[d==person].sum(0),0.,atol=1.e-13)


def test_same_channel_projection_and_pooled_constraint():
    rng=np.random.default_rng(42)
    diff=rng.normal(size=(5,6,6))
    b,w=rng.normal(size=(2,5,6))
    coefficients=rng.normal(size=(9,6))
    raw=np.einsum('ijk,jk->ik',diff,coefficients[:6])+.5*coefficients[6]
    raw+=b*coefficients[7]+w*coefficients[8]
    full=model.design(diff,b,w,'joint')
    np.testing.assert_allclose(full@coefficients.ravel(),raw-raw.mean(1,keepdims=True),atol=1.e-12)
    coefficients[8]=coefficients[7]
    linked=model.design(diff,b,w,'linked')
    np.testing.assert_allclose(linked@coefficients[:8].ravel(),full@coefficients.ravel(),atol=1.e-12)


def test_identical_disagreement_baseline_and_mass():
    d,x,y,q=example()
    forecasts,record=model.forecast(d,x,y,q)
    m=x[:,0].sum(1)
    h=q[:,0].sum(1)
    expected,_=base.forecast(x,m,d,y,q,h)
    np.testing.assert_allclose(expected[base.NAMES.index('redistribute/diagonal')],record['baseline'],atol=1.e-12)
    np.testing.assert_allclose(forecasts.sum(2),np.tile(h,(8,1)),atol=1.e-13)
    assert forecasts.shape==(8,2,6) and forecasts.min()>=0 and record['gradient']<1.e-8
    assert record['replay']<1.e-7 and record['projection']<1.e-11
    assert len(model.NAMES)==len(set(model.NAMES))==8


def test_new_features_detect_common_shift_in_identical_predictions():
    rng=np.random.default_rng(33)
    d=np.repeat(np.arange(20),2)
    z=rng.dirichlet(np.full(6,5.),size=len(d))
    x=np.repeat(z[:,None,:],6,axis=1)*.25
    y=.25*(.5*z+.5/6)
    p,stats=model.forecast(d,x,y,x[:2])
    assert abs(p[-1]-y[:2]).sum()<abs(np.asarray(stats['baseline'])-y[:2]).sum()


def test_order_equivariance_and_no_within_person_information_for_singleton():
    d,x,y,q=example()
    a,one=model.forecast(d,x,y,q)
    b,two=model.forecast(d,x,y,q[::-1])
    np.testing.assert_allclose(a,b[:,::-1],atol=1.e-12)
    assert one['center']==two['center'] and one['scale']==two['scale']
    d=np.arange(len(y))
    p,_=model.forecast(d,x,y,q[:1])
    np.testing.assert_allclose(p[0],p[-1],atol=1.e-10)


def test_invalid_masses_and_missing_values_are_rejected():
    d,x,y,q=example()
    with pytest.raises(ValueError):
        model.forecast(d,x,2*y,q)
    q[0,0,1]=np.nan
    with pytest.raises(ValueError):
        model.forecast(d,x,y,q)
