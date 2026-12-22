import numpy as np
from scripts import trajectory1067_issue as model
from scripts import trajectory1067_verify as audit


def test_density_ratio_equals_conditional_when_sources_are_incomplete():
    rng = np.random.default_rng(59)
    t = np.array([20,60,120,240,120])
    g = np.array([0,0,1,1,2])
    q = np.array([15,40,90,180,300])
    y = rng.normal(size=(310,5))
    y[rng.random(size=y.shape)<.2] = np.nan
    y[:2] = np.nan
    v = np.array([.03,.22,.07,.02])
    r = .02*np.eye(5)+.1*(g[:,None]==g)
    baseline = rng.normal(size=(310,len(q)))
    for lab in ['Kiselev','Weizmann']:
        issued = model.predict(lab,y,t,q,v,r,baseline)
        replay = audit.rebuild(lab,y,t,q,v,r,baseline)
        for a,b in zip(issued,replay,strict=True):
            np.testing.assert_allclose(a,b,rtol=0.,atol=2.e-12)


def test_diagonal_covariance_gives_no_gate():
    s = np.array([[.4,.2,.3],[.2,.3,.2]])
    y,e,rho = audit.rebuild('Weizmann',s,np.array([15,90,120]),np.array([120]),
                            np.zeros(4),np.eye(3),np.ones((2,1)))
    np.testing.assert_array_equal(e,0.)
    np.testing.assert_array_equal(y[0],y[1])
    np.testing.assert_array_equal(rho,0.)
