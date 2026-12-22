import numpy as np
from scripts import trajectory1065_verify as audit
from scripts import trajectory1065_issue as model


def test_rebuild_heteroscedastic_features_and_partial_clocks():
    rng = np.random.default_rng(59)
    t = np.array([20,60,120,240,120])
    g = np.array([0,0,1,1,2])
    q = np.array([15,40,90,180,300])
    y = rng.normal(size=(310,5))
    y[rng.random(size=y.shape)<.2] = np.nan
    y[:2] = np.nan
    v = np.array([.03,.22,.07,.02])
    r = .02*np.eye(5)+.1*(g[:,None]==g)
    np.testing.assert_allclose(audit.rebuild(y,t,g,q,v,r),model.design(y,t,g,q,v,r),rtol=0.,atol=2.e-12)


def test_wrong_weights_detected_by_gradient():
    rng = np.random.default_rng(1065)
    x,y = rng.normal(size=(115,16)),rng.normal(size=115)
    p = model.start('Weizmann')
    mass = np.full(len(x),1./len(x))
    coefs = np.stack([model.solve(x,y,mass,p,k) for k in range(9)])
    assert audit.stationarity(x,y,mass,'Weizmann',coefs)<1.e-7
    coefs[7,0] += .2
    with np.testing.assert_raises(AssertionError):
        audit.stationarity(x,y,mass,'Weizmann',coefs)
