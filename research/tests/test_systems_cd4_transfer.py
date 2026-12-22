import numpy as np
import pytest
from scripts import systems_cd4_transfer as model


def test_blocked_pair_cannot_request_held_outcomes():
    labels = model.inputs.SITES
    for fold in range(3):
        train,test = model.split(fold)
        assert not set(train)&set(test) and len(train)==4 and test==labels[fold*2:fold*2+2]
        with pytest.raises(ValueError):
            model.outcome(test[0],train,{},None,None)
    with pytest.raises(ValueError):
        model.split(3)


def test_diagnostic_cannot_enter_any_estimator():
    rng = np.random.default_rng(42)
    names = [*model.ANCHOR,model.prior.DIAGNOSTIC]
    p = rng.random((61,len(names)))
    x,q,y = rng.poisson(1.3,(128,6)),rng.poisson(2.,(61,6)),rng.poisson(1.3,128)
    first = model.context(names,p,x,q,y)
    p[:,-1] = np.nan
    second = model.context(names,p,x,q,y)
    for a,b in zip(first,second,strict=True):
        assert np.isfinite(b).all()
        np.testing.assert_equal(a,b)
    np.testing.assert_allclose(first[0],p[:,:3].mean(1))
    with pytest.raises(ValueError):
        model.context(names+names,p,x,q,y)


def test_regularized_residual_matches_augmented_least_squares():
    rng = np.random.default_rng(27)
    z = rng.normal(size=(80,12))
    w = rng.dirichlet(np.ones(80))
    x = rng.normal(size=(32,12))
    y = rng.normal(size=80)
    pred,coeff = model.linear(z,x,y,w)
    aug = np.vstack([np.sqrt(w)[:,None]*z,np.sqrt(model.PENALTY)*np.eye(z.shape[1])])
    ref = np.linalg.lstsq(aug,np.r_[np.sqrt(w)*y,np.zeros(z.shape[1])],rcond=None)[0]
    np.testing.assert_allclose(pred,x@ref,atol=1.e-11,rtol=0.)
    np.testing.assert_allclose(coeff,ref,atol=1.e-11,rtol=0.)
