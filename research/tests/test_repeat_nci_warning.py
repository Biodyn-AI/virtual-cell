import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative
from scripts import repeat_nci_warning as warnings


def sample():
    rng = np.random.default_rng(434)
    p = rng.random((100,7))
    p[0,:2] = [0.,1.]
    y = (rng.random(100)<.45*p[:,5]+.15).astype(float)
    w = rng.uniform(.1,.8,100)
    return p,y,w/w.sum()


def test_logistic_derivatives_are_correct():
    p,y,w = sample()
    f = lambda b:warnings.logistic(p,y,w,b)
    b = np.linspace(-1.,1.,8)
    _,g,h = f(b)
    np.testing.assert_allclose(approx_derivative(lambda t:f(t)[0],b).ravel(),g,atol=1.e-9)
    np.testing.assert_allclose(approx_derivative(lambda t:f(t)[1],b),h,atol=1.e-9)
    assert np.linalg.eigvalsh(h).min()>0


def test_simplex_and_logistic_stationarity_and_output():
    p,y,w = sample()
    estimators = warnings.fit(p,y,w)
    a = estimators['simplex']
    assert np.isclose(sum(a),1.) and a.min()>=0.
    gradient = 2*(p.T@(w*(p@a-y))+.001*(a-1/7))
    assert gradient@a-gradient.min()<1.e-9
    _,g,h = warnings.logistic(p,y,w,estimators['joint'])
    assert abs(g).max()<1.e-6 and np.linalg.eigvalsh(h).min()>0
    forecasts = warnings.apply(p,estimators)
    assert forecasts.shape==(100,6) and 0<=forecasts.min()<=forecasts.max()<=1
    np.testing.assert_allclose(forecasts[:,0],p.mean(1))
    np.testing.assert_allclose(forecasts[:,2],p@a)


def test_pair_selection_uses_all_21_opportunities_and_breaks_ties_by_index():
    p,y,w = sample()
    p[:,5] = p[:,6] = y
    assert warnings.fit(p,y,w)['pair']==(5,6)
    assert warnings.fit(np.full_like(p,.5),y,w)['pair']==(0,1)


def test_changing_query_rows_cannot_affect_fitted_models():
    p,y,w = sample()
    fit = warnings.fit(p,y,w)
    original = warnings.apply(p,fit)
    altered = warnings.apply(np.vstack([p,np.ones_like(p)]),fit)
    np.testing.assert_allclose(original,altered[:len(p)],atol=1.e-14)


def test_incomplete_ledger_and_bad_weights_rejected():
    p,y,w = sample()
    with pytest.raises(ValueError):warnings.fit(p[:,:6],y,w)
    with pytest.raises(ValueError):warnings.fit(p,y,w*.2)
    p[3,0] = np.nan
    with pytest.raises(ValueError):warnings.fit(p,y,w)


def test_net_matches_the_unchanged_distribution_models():
    import torch
    from scripts import repeat_nci_mixture as old
    torch.set_num_threads(1)
    rng = np.random.default_rng(3)
    x,y = rng.normal(size=(500,88)),rng.normal(size=500)
    w = np.full(500,.002)
    y[0] = -1.+1.e-10
    args = dict(steps=6,tail=4,every=2)
    a,at = old.train(x,y,w,43201,**args)
    b,bt = warnings.train(x,y,w,43201,**args)
    assert [z[0] for z in bt]==[z[0] for z in at]
    assert tuple(b)==warnings.NETS
    for name in warnings.NETS[:2]:
        for key in a[name]:assert torch.equal(a[name][key],b[name][key])
    assert warnings.event(y)[0]==0
