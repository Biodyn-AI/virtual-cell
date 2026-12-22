import numpy as np
from scripts.mask1092 import recover, factors


def test_identical_masks_match_complete_solve():
    rng=np.random.default_rng(1092)
    a,b,q=rng.normal(size=(61,18)),rng.normal(size=(61,14)),rng.normal(size=(4,18))
    prior=factors(np.c_[a,b],np.eye(32)/32,np.eye(32)/32)
    full=recover(a,b,q,prior)
    q[2,:3]=np.nan
    partial=recover(a,b,q,prior)
    for k in full:
        np.testing.assert_allclose(full[k][0],partial[k][0],atol=1.e-9)
        assert np.isfinite(partial[k]).all()
    # Full-data ridge penalty stays fixed when coordinates are missing.
    u=a[:,3:]
    penalty=.5*(a*a).sum()/a.shape[1]
    expected=q[2,3:]@np.linalg.solve(u.T@u+penalty*np.eye(u.shape[1]),u.T@b)
    np.testing.assert_allclose(partial['ridge'][2],expected,atol=1.e-9)
