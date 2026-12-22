import numpy as np
from scripts import protein1070_issue as fit
from scripts import protein1070_replay as audit


def test_rebuild_uses_inclusive_neighbors_and_historical_order():
    rng = np.random.default_rng(59)
    for n in (33,91):
        a,b,p,q = rng.random((n,6)),rng.random((n,6)),rng.random((7,n,6)),rng.integers(0,3,size=(n,5))
        q[:27] = q[0]
        x = fit.design(a,b,p,q)
        y = audit.columns(a,b,p,q)
        for actual,expected in zip(y,x,strict=True):
            np.testing.assert_allclose(actual,expected,rtol=0.,atol=2.e-13)


def test_control_disappears_when_all_predictions_equal():
    a = np.full((27,6),.5)
    x = audit.columns(a,a,np.tile(a,(7,1,1)),a[:,:5])
    np.testing.assert_allclose(x,0.,atol=1.e-14)
