import numpy as np
import pytest

from scripts import systems_citrate_tangent as model


def test_derivative_matches_literal_convolution_and_preserves_mass():
    rng = np.random.default_rng(92)
    a = rng.dirichlet(np.ones(3), size=4)
    b = rng.dirichlet(np.ones(5), size=4)
    x = model.derivative(a,b)
    assert x.shape==(4,6,6)
    np.testing.assert_allclose(x.sum(1),0.,atol=1.e-13)
    for i in range(len(a)):
        for j in range(6):
            def perturb(t):
                l,r = a[i].copy(),b[i].copy()
                if j<2:
                    l[j+1] *= np.exp(t)
                else:
                    r[j-1] *= np.exp(t)
                h = np.convolve(l/l.sum(),r/r.sum())[1:]
                return h/h.sum()
            ref = (perturb(1.e-5)-perturb(-1.e-5))/2.e-5
            np.testing.assert_allclose(x[i,:,j],ref,rtol=0.,atol=2.e-11)
    assert not model.derivative(np.eye(3)[:1],np.eye(5)[:1]).any()


def test_joint_kernel_matches_explicit_product_features():
    rng = np.random.default_rng(12)
    z = rng.normal(size=(8,5))
    d = rng.normal(size=(8,6,6))
    d -= d.mean(1,keepdims=True)
    truth = rng.normal(size=(5,6))
    w = rng.dirichlet(np.ones(5))
    take = np.arange(8)<5
    k = z@z.T
    eye = np.eye(6)-1./6.
    h = np.concatenate([np.sqrt(.75)*d,np.tile(np.sqrt(.05)*eye,(8,1,1))],axis=2)
    design = np.einsum('ip,ijk->ijpk',z,h).reshape(48,-1)
    target = truth.ravel()
    f = design[:30]
    weights = np.repeat(w,6)
    coeff = np.linalg.solve((f.T*weights)@f+.04*np.eye(f.shape[1]),f.T@(weights*target))
    predicted,gap = model.kernel(k,d,take,truth,w,.75,1./5.,True)
    np.testing.assert_allclose(predicted.ravel(),design[30:]@coeff,rtol=0.,atol=1.e-11)
    assert gap<1.e-10


def test_first_order_model_has_no_access_to_hidden_labels():
    rng = np.random.default_rng(50)
    d = np.repeat(np.arange(7),2)
    hidden = d==0
    inputs = rng.random((len(d),33))
    for k,j in [(0,4),(4,9),(16,20),(20,25)]:
        inputs[:,k:j] /= inputs[:,k:j].sum(1,keepdims=True)
    outer = rng.dirichlet(np.ones(6),size=(len(d),6))*.3
    inner = outer.copy()
    inner[hidden] = np.nan
    y = rng.dirichlet(np.ones(6),size=len(d))*.3
    with pytest.raises(ValueError):
        model.fit(hidden,d,inner,outer,y,inputs)
    y[hidden] = np.nan
    pred,old,checks = model.fit(hidden,d,inner,outer,y,inputs)
    assert pred.shape==(7,2,6) and old.shape==(2,6) and pred.min()>=0
    np.testing.assert_allclose(pred.sum(2),.3,atol=1.e-12)
    assert max(checks)<1.e-7
    changed = outer.copy()
    changed[~hidden] = np.nan
    np.testing.assert_equal(model.fit(hidden,d,inner,changed,y,inputs)[0],pred)
    with pytest.raises(ValueError):
        model.fit(np.arange(len(d))==0,d,inner,outer,y,inputs)
