import numpy as np
import pytest

from scripts.repeat_percentile_calibration import design, moments, fit, predict, choose


def samples():
    rng = np.random.default_rng(42)
    x = rng.poisson(1.7, size=(9, 15, 6))
    direct, ordered, y = rng.uniform(.1, .9, size=(3, *x.shape))
    weights = rng.random(9)
    z = np.stack([design(*values) for values in zip(x, direct, ordered)])
    return x, direct, ordered, y, weights, z


def test_identical_and_permuted_inputs():
    x, p, q, y, w, z = samples()
    np.testing.assert_allclose(design(x[0, ::-1], p[0, ::-1], q[0, ::-1]), z[0], atol=1e-14)
    assert np.isfinite(design(np.zeros_like(x[0]), p[0], q[0])).all()
    with pytest.raises(ValueError):
        design(x[0], p[0], q[0, :-1])


@pytest.mark.parametrize('mode', ['adaptive', 'intercept', 'scale'])
def test_exact_ordinary_ridge(mode):
    x, p, q, y, w, z = samples()
    gram, rhs = moments(p, q, y)
    model = fit(z, gram, rhs, w, mode, .01)
    # Construct every cell-level design row explicitly as a separate reference.
    w = w/w.sum()
    mean = w @ z
    sd = np.sqrt(w @ (z-mean)**2)
    centered = np.clip((z-mean)/sd,-3,3)
    h = np.column_stack([np.ones(len(z)),centered]) if mode!='intercept' else np.ones((len(z),1))
    result = np.stack([predict(model, *v) for v in zip(x, p, q)])
    for marker in range(6):
        a = (p[:,:,marker]-.5)[:,:,None] * h[:,None,:]
        if mode!='scale':
            a = np.concatenate((a,(q[:,:,marker]-p[:,:,marker])[:,:,None]*h[:,None,:]),axis=2)
        A = a.reshape(-1,a.shape[-1])
        b = (y[:,:,marker]-p[:,:,marker]).ravel()
        weight = np.repeat(w/p.shape[1],p.shape[1])
        beta = np.linalg.solve(A.T @ (weight[:,None]*A)+.01*np.eye(A.shape[1]), A.T @ (weight*b))
        expected = (p[:,:,marker]+a@beta).clip(0,1)
        np.testing.assert_allclose(result[:,:,marker],expected,atol=1.e-12,rtol=0.)


def test_tuning_ties_favor_larger_penalty():
    x, p, q, _, w, z = samples()
    gram, rhs = moments(p, q, p)
    model, errors = choose(z,gram,rhs,w,np.repeat(['a','b','c'],3),'adaptive')
    assert model['penalty']==.1
    assert len(errors)==4 and all(v==0 for v in errors.values())
    np.testing.assert_array_equal(p[0], predict(model,x[0],p[0],q[0]))
