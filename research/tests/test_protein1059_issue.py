import numpy as np
from scripts import protein1059_issue as fit


def example():
    rng = np.random.default_rng(59)
    a,b = rng.random((2,85,6))
    p = rng.random((7,85,6))
    return a,b,p


def test_plan_is_checked_before_model_inputs(tmp_path):
    with np.testing.assert_raises(FileNotFoundError):
        fit.issue(tmp_path,'invalid')


def test_context_alignment_and_other_markers_only():
    a,b,p = example()
    x = fit.design(a,b,p,0)
    assert x.shape==(85,6,18)
    np.testing.assert_allclose(x.mean(0),0.,atol=1.e-14)
    changed = p.copy()
    # Move the other markers into the interior of the clipped disagreement scale.
    changed[:,2,1:] = a[2,1:]+.01
    assert np.max(abs(fit.design(a,b,changed,0)[:,0]-x[:,0]))>1.e-5
    np.testing.assert_array_equal(fit.design(a,b,p,1)[:,0],fit.design(a,b,changed,1)[:,0])
    np.testing.assert_array_equal(x[:,:,:3],fit.design(a,b,p,9)[:,:,:3])


def test_sufficient_statistics_match_explicit_ridge_fit():
    a,b,p = example()
    y = np.random.default_rng(154).normal(size=(85,6))
    x = fit.design(a,b,p,0)
    q = fit.moments(x,y)
    stats = np.broadcast_to(q,(4,*q.shape))
    weights = fit.solve(stats,0)
    wide = np.concatenate([x,(x[:,:,None,:]*np.eye(6)[None,:,:,None]).reshape(85,6,-1)],2)
    flat = wide.reshape(y.size,-1)
    lam = np.r_[np.full(3,.002),np.full(15,.01)]
    coef = np.linalg.solve(flat.T@flat+np.diag(np.r_[lam,np.tile(2*lam,6)])*(y*y).sum(),flat.T@y.ravel())
    np.testing.assert_allclose(np.einsum('nmd,md->nm',x,weights),wide@coef,atol=1.e-11,rtol=0.)


def test_control_columns_are_disabled():
    a,b,p = example()
    np.testing.assert_array_equal(fit.design(a,b,p,2)[:,:,3:],0.)
    np.testing.assert_array_equal(fit.design(a,b,p,3)[:,:,2::3],0.)
    q = fit.moments(fit.design(a,b,p,0),b-a)
    w = fit.solve(np.repeat(q[None],4,0),4)
    np.testing.assert_array_equal(w,np.repeat(w[:1],6,0))
