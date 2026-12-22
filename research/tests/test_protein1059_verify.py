import numpy as np
from scripts import protein1059_verify as check
from scripts import protein1059_issue as fit


def test_block_solver_and_predictions_match_explicit_regression():
    rng = np.random.default_rng(108)
    a = rng.random((65,6))
    b = a+.03*rng.normal(size=a.shape)
    p = a+.02*rng.normal(size=(7,*a.shape))
    y = rng.normal(size=a.shape)
    for k in range(10):
        x = fit.design(a,b,p,k)
        w = check.regress(np.repeat(fit.moments(x,y)[None],4,axis=0),k)
        weights = fit.solve(np.repeat(fit.moments(x,y)[None],4,axis=0),k)
        np.testing.assert_allclose(w,weights,rtol=0.,atol=2.e-12)
        for j in range(6):
            np.testing.assert_allclose(check.single(a,b,p,j,k),x[:,j],rtol=0.,atol=2.e-13)


def test_scalar_replay_excludes_other_markers_only_for_self_control():
    rng = np.random.default_rng(59)
    a,b,p = rng.random((3,60,6))
    profiles = np.repeat(p[None],7,0)
    x = check.single(a,b,profiles,0,1)
    profiles[:,3,1:] = 0.
    np.testing.assert_allclose(check.single(a,b,profiles,0,1),x,atol=1.e-14)
