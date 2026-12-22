import numpy as np
import pytest
from scipy.optimize import minimize

from scripts import systems_cd4_transport_test as m


def test_stacking_matches_alternative_simplex_optimizer_and_rejects_bad_inputs():
    rng = np.random.default_rng(16)
    z = rng.normal(size=(500,7)) @ np.diag([1.,1.,.05,2.,4.,.1,.15])
    matrix = z.T@z/len(z)
    weights,gap = m.combine(matrix)
    assert gap<1.e-9 and weights.min()>=0 and abs(weights.sum()-1.)<1.e-12
    a = matrix+m.PENALTY*np.eye(len(matrix))
    other = minimize(lambda v:v@a@v,np.full(7,1./7.),jac=lambda v:2*a@v,
        bounds=[(0.,1.)]*7,method='SLSQP',constraints=[dict(type='eq',fun=lambda v:v.sum()-1.)],
        options={'ftol':1.e-14})
    assert other.success
    np.testing.assert_allclose(weights,other.x,rtol=0.,atol=2.e-6)
    zeros,_ = m.combine(np.zeros((3,3)))
    np.testing.assert_allclose(zeros,np.full(3,1./3.),atol=1.e-12)
    with pytest.raises(ValueError):
        m.combine(np.diag([-1.,1.]))


def test_changing_a_calibrated_diagnostic_cannot_change_training_features():
    rng = np.random.default_rng(17)
    names = [m.prior.PRIMARY,*m.inputs.PUBLIC,*m.prior.dpt.METHODS,m.prior.DIAGNOSTIC]
    p = rng.random((72,len(names)))
    e = rng.random((72,6))
    x,q,y = rng.poisson(1.3,(128,6)),rng.poisson(2.,(72,6)),rng.poisson(1.3,128)
    both = m.context(names,p,e,x,q,y)
    p[:,-1] = np.nan
    altered = m.context(names,p,e,x,q,y)
    for first,second in zip(both,altered,strict=True):
        np.testing.assert_equal(first,second)
        assert np.isfinite(first).all()
    np.testing.assert_allclose(both[0],(p[:,0]+e[:,1]+e[:,4])/3.)
    p[:,1:7] = 10.
    # Updating the older public configuration cannot alter the substituted 894 bank.
    for a,b in zip(both[:4],m.context(names,p,e,x,q,y)[:4],strict=True):
        np.testing.assert_equal(a,b)


def test_outer_pair_is_inaccessible_and_mixing_groups_are_fixed():
    for k in range(3):
        train,test = m.previous.split(k)
        assert not set(train).intersection(test) and len(train)==4
        with pytest.raises(ValueError):
            m.nested({},set(train)|set(test),test,{})
    assert len(m.BLOCKS['balanced'])==7
    for name in ['local','rotated']:
        assert set(m.BLOCKS['balanced'])&set(m.BLOCKS[name])==set(m.BLOCKS['absent'])


def test_end_to_end_with_synthetic_reference_groups(monkeypatch):
    # Keep one paired group label separate in both calibration and final fitting.
    rng = np.random.default_rng(900)
    names = [m.prior.PRIMARY,*m.inputs.PUBLIC,*m.prior.dpt.METHODS,m.prior.DIAGNOSTIC]
    parts,views = {},{}
    train,test = m.previous.split(1)
    for s in m.SITES:
        p = m.project(rng.random((64,len(names))))
        e = m.project(rng.random((64,6)))
        x,q,y = rng.poisson(1.3,(128,6)),rng.poisson(2.,(64,6)),rng.poisson(1.1,128)
        parts[s] = m.context(names,p,e,x,q,y)
        views[s] = dict(ends=np.array([64]),weight=np.full(64,1/64),q=[q],
                        maps=[rng.random((64,10)) for _ in range(3)])
    seen = []
    def answer(s,allowed,*_):
        assert s not in test and set(allowed)==set(train)
        seen.append(s)
        return rng.random(64)
    monkeypatch.setattr(m.inputs,'manifest',lambda: {})
    monkeypatch.setattr(m.prior.prior,'load_module',lambda *_: type("R",(),{"read_targets":None}))
    monkeypatch.setattr(m.previous,'outcome',answer)
    forecasts,inner,coef,gram,gap = m.nested(parts,train,test,views)
    assert seen==train and list(inner)==train and list(forecasts)==test
    assert (coef>=0).all() and gap<1.e-10 and gram.shape==(4,11,11)
    np.testing.assert_allclose(coef.sum(1),1.,atol=1.e-12)
    for f in forecasts.values():
        np.testing.assert_allclose(f.mean(0),.5,atol=1.e-12)
        np.testing.assert_allclose(f[:,-4:],f[:,9:20]@coef.T,atol=1.e-11)
