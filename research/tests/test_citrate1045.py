"""Direct primal, path, calibration, exclusion and inherited roster checks."""
import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import rel_entr

from scripts import citrate1045 as model
from scripts import citrate1045_score as score


def test_primal_against_dual_and_fixed_marginal():
    rng = np.random.default_rng(140)
    P = rng.dirichlet(np.ones(3), (3, 2))
    F = rng.normal(size=(3, 2, 3, 4))
    weights = np.array([[.25, .75], [.6, .4], [.2, .8]])
    q, dual, err = model.project(P, F, weights, .1)
    assert err < 1.e-8
    for i, (p, f, w) in enumerate(zip(P, F, weights)):
        def objective(x):
            z = x.reshape(2, 3)
            mismatch = np.einsum('g,gs,gsj->j', w, z, f)
            return w @ rel_entr(z, p).sum(1) + 5.*(mismatch @ mismatch)
        fit = minimize(objective, p.ravel(), method='SLSQP', bounds=[(1.e-12, 1.)]*6,
                       constraints=dict(type='eq', fun=lambda x:x.reshape(2, 3).sum(1)-1.),
                       options=dict(ftol=1.e-13, maxiter=500))
        assert fit.success
        assert objective(q[i]) == pytest.approx(fit.fun, abs=1.e-9)
        np.testing.assert_allclose(q[i], fit.x.reshape(2, 3), atol=1.e-6)
        np.testing.assert_allclose(np.einsum('g,gs,gsj->j',w,q[i],f), -.1*dual[i], atol=1.e-8)
    np.testing.assert_allclose(q.sum(2), 1., atol=1.e-12)


def test_structural_zeros_and_one_newton_step():
    law = np.array([[[0.,.2,.8]]])
    f = np.array([[[[200.],[-1.],[2.]]]])
    _, b, err = model.project(law, f, np.ones((1,1)), .1, linear=True)
    assert b[0,0] == pytest.approx(-1.4/(.1+3.4-1.4**2))
    assert err < 1.e-10
    q, _, _ = model.project(law, f, np.ones((1,1)), .01)
    assert q[0,0,0] == 0.
    assert q[0,0,2] < .8


def example():
    rng = np.random.default_rng(875)
    d = np.array([1,1,2,3,3,4,5,6])
    key = d-1
    n = len(d)+max(d)
    source = rng.dirichlet(np.ones(15), n).reshape(n,5,3)
    obs = np.c_[rng.dirichlet(np.ones(5), n),rng.dirichlet(np.ones(4), n)]
    return d, dict(path=model.bridge.pathlaw(source, False),uniform=model.bridge.pathlaw(source, True),
                   key=key,known=rng.dirichlet(np.ones(6), max(d)),m0=np.full(max(d),.11),
                   observed=obs,reliability=np.ones_like(obs)*.8)


def test_conditional_counts_missing_and_reference_transfer():
    d, x = example()
    channels, report = model.prepare(x)
    law, f = channels['full']
    n = len(d)
    assert law.shape == (n,6,4) and f.shape == (n,6,4,9)
    # K=1 with the first atom lost leaves neither product labeled.
    assert not f[:,0,2].any()
    # K=6 leaves J=5 and L=4 on every supported path.
    np.testing.assert_allclose(law[:,5,3],1.)
    g = x['observed'][:n,4]
    np.testing.assert_allclose(f[:,5,3,4],.8*(1.-g)/np.sqrt(g+.04))
    assert abs(channels['unpaired'][0]-law).max()>1.e-4
    np.testing.assert_allclose(law.sum(2),1.,atol=1.e-12)
    assert not channels['first'][1][:,:,:,5:].any()
    assert report['reference_gap']<1.e-8
    x['reliability'][:]=0.
    channels, report = model.prepare(x)
    assert not report['reference_dual'].any()
    A = x['known'][x['key']]
    D, _, _, _ = model.directions(A,*channels['full'])
    np.testing.assert_allclose(D,0.,atol=1.e-12)


def test_direction_scale_and_first_order():
    d,x = example()
    channels,_ = model.prepare(x)
    A = x['known'][x['key']]
    T,F = channels['linear']
    deltas, b, _, _ = model.directions(A,T,F,linear=True)
    prior = .98*A+.02/6.
    P = (T*prior[:,:,None]).reshape(len(d),1,-1)
    tilted = model.tilt(P,F.reshape(len(d),1,-1,9),b[:,0]*1.e-6)[0].reshape(len(d),6,4)
    np.testing.assert_allclose((tilted.sum(2)-prior)/1.e-6, deltas[:,:,0], atol=2.e-6)
    u = np.full(len(d),1/len(d))
    X, _ = model.design(deltas,u)
    assert X.shape==(len(d),6,21)
    np.testing.assert_allclose(X.sum(1),0.,atol=1.e-12)
    assert u @ (X**2).sum((1,2)) == pytest.approx(1.)


def test_complete_exclusion_outputs_and_mismatch():
    d,x = example()
    h = d==1
    m = np.linspace(.1,.45,len(d))
    A = x['known'][x['key']]
    channels,_ = model.prepare(x)
    truth = A[:,::-1].copy()
    truth[h] = np.nan
    pred,info = model.fit(d,h,m,A,channels,truth)
    assert pred.shape == (8,2,6) and pred.min()>=0.
    np.testing.assert_allclose(pred.sum(2),1.)
    np.testing.assert_allclose(pred[1,0]-A[0],pred[1,1]-A[1],atol=1.e-12)
    assert np.all(info['mismatch'][:,1] <= info['mismatch'][:,0]+1.e-10)
    truth[0]=A[0]
    with pytest.raises(ValueError,match='exclusion'):
        model.fit(d,h,m,A,channels,truth)
    h[0]=False
    with pytest.raises(ValueError,match='exclusion'):
        model.fit(d,h,m,A,channels,truth)


def test_exact_competitor_order():
    assert model.NAMES[-1]=='inverse1045'
    assert model.NAMES[1]=='inverse1045/pooled'
    assert score.REFERENCES[-2:]==['flow1038','flow1038/magnitude']
    assert len(set(score.REFERENCES+model.NAMES))==43
