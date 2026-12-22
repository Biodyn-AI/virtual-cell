import numpy as np
from scripts import systems_division_incidence_diagnostics as audit


def test_exact_bound_including_zero_change_and_both_limits():
    p=np.array([.5,.5,.5,.5,.4])
    change=np.array([.25,.25,-.25,.25,0.])
    y=np.array([1.,0.,1.,1.,0.])
    w=np.array([.3,.2,.1,.2,.2])
    groups=np.array([1,1,2,3,4])
    base=w@((p-y)**2)
    oracle=audit.bound(p,change,y,w,groups)
    assert oracle["zero"]==2 and oracle["one"]==1
    actual=w@((p+change*np.array([.4,.4,0.,1.,0.])-y)**2)
    np.testing.assert_allclose(oracle["loss"],actual)
    np.testing.assert_allclose(oracle["gain"],base-actual)
    optimum=np.inf
    for c in np.linspace(0,1,1001):
        optimum=min(optimum,w@((p+c*change-y)**2))
    aggregate=audit.bound(p,change,y,w,np.zeros(len(y)))
    assert aggregate["loss"]<=optimum+1.e-12
    assert oracle["loss"]<aggregate["loss"]
