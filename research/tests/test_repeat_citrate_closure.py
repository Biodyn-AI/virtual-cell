"""Direct optimization and prediction checks on artificial compositions."""
import numpy as np
import pytest
from scipy.optimize import minimize

from scripts.repeat_citrate_closure import forecast


def example():
    rng = np.random.default_rng(945)
    x = rng.random((29, 4))
    mass = rng.uniform(.03, .4, len(x))
    donor = np.arange(len(x))//3
    basis = rng.dirichlet(np.ones(6), size=(len(x), 2))
    y = .4*basis[:, 0]+.5*basis[:, 1]+.1*rng.dirichlet(np.ones(6), size=len(x))
    y[2] = [.6, .2, .2, 0., 0., 0.]
    return x, y, basis, mass, donor, donor == 4


def test_direct_constrained_fit():
    x, y, basis, mass, donor, held = example()
    predicted, details = forecast(x, y, basis, mass, donor, held)
    train = ~held
    w = np.array([1./sum(donor==k) for k in donor[train]])
    z = x**.5
    z -= np.average(z[train], weights=w, axis=0)
    z /= np.sqrt(np.average(z[train]**2, weights=w, axis=0))
    z = np.column_stack((np.ones(len(z)), z))
    w *= mass[train]
    w /= w.sum()

    def predict(v):
        return z@v[2:].reshape(-1,6) + np.einsum('ijk,j->ik',basis,v[:2])

    def loss(v):
        r = (predict(v)-y)[train]
        return w@(.06*(np.hypot(.03,r)-.03)).sum(1) + 2.*(v[8:]@v[8:])

    def closure(v):
        target = np.zeros(5)
        target[0] = 1.-v[:2].sum()
        return v[2:].reshape(5,6).sum(1)-target

    direct = minimize(loss, np.r_[.5,.5,np.zeros(30)], method='SLSQP',
                      constraints=[dict(type='eq',fun=closure),dict(type='ineq',fun=lambda v: 1.-v[:2].sum())],
                      bounds=[(0.,1.)]*2+[(None,None)]*30,options=dict(ftol=1.e-13,maxiter=300))
    assert direct.success
    q = predict(direct.x)[held].clip(min=0.)
    np.testing.assert_allclose(q/q.sum(1,keepdims=True),predicted,atol=2.e-6,rtol=0.)
    assert details['imbalance']<1.e-12 and details['stationarity']<1.e-9


def test_fixed_labels_and_ablation():
    x,y,basis,mass,donor,held = example()
    for options in ({},dict(closed=False),dict(h=None),dict(weighted=False),dict(h=.015)):
        a,check = forecast(x,y,basis,mass,donor,held,**options)
        hidden = y.copy()
        hidden[held] = np.nan
        b,_ = forecast(x,hidden,basis,mass,donor,held,**options)
        np.testing.assert_array_equal(a,b)
        assert np.min(a)>=0 and check['stationarity']<1.e-9
        np.testing.assert_allclose(a.sum(1),1.,atol=1.e-13)
        if options.get('closed') is False:
            assert check['imbalance']>1.e-5
    empty,_ = forecast(x,y,basis[:,:0],mass,donor,held)
    assert np.max(abs(a-empty))>.01


def test_invalid_split_or_template():
    x,y,basis,mass,donor,held = example()
    for bad in [
        (x,y,basis,mass,donor,np.arange(len(y))==0),
        (x,y,basis*1.1,mass,donor,held),
        (x,y,basis,mass*0.,donor,held),
    ]:
        with pytest.raises(ValueError):
            forecast(*bad)
