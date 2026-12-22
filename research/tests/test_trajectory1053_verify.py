import numpy as np
from scripts import trajectory1053_issue as fit
from scripts import trajectory1053_verify as audit


def test_recover_posterior_by_classwise_factorization_and_mask():
    rng = np.random.default_rng(2026)
    y = rng.normal(size=(130,5))
    y[rng.random(y.shape)<.35] = np.nan
    y[0] = np.nan
    t = np.array([20,60,120,240,120])
    groups = np.array([0,0,0,0,1])
    q = np.array([15,40,90,180,300])
    noise = np.array([.41,.2,.1,.18,.32])
    expected,w = fit.infer(y,t,groups,noise,q)
    z,p = audit.posterior(y,t,groups,noise,q)
    np.testing.assert_allclose(z,expected,rtol=0.,atol=2.e-12)
    np.testing.assert_allclose(w,p,rtol=0.,atol=2.e-12)
    expected,_ = fit.infer(y,t,groups,noise,q,correlation=0)
    z,_ = audit.posterior(y,t,groups,noise,q,rho=0)
    np.testing.assert_allclose(z,expected,rtol=0.,atol=2.e-12)


def test_control_mixtures_are_ordered_by_registry_not_loss():
    names,pairs = audit.controls()
    z = np.random.default_rng(3).normal(size=(14,11))
    x = np.stack([z[a]*w+z[b]*(1.-w) for a,b,w in pairs])
    np.testing.assert_array_equal(x[:14],z)
    assert len(names)==len(pairs)==248
    assert names[14]=='25%:1053.zero_mean+1053.parent'
    np.testing.assert_allclose(x[-1],.75*z[12]+.25*z[13])
