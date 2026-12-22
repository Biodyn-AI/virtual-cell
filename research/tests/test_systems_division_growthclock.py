import numpy as np
from scripts import systems_division_growthclock as m


def test_predecessors_stop_at_divisions_and_discontinuities():
    # A mother with two daughters does not extend the daughter's history.
    obs=[(j,j,0,0,float(j+1),1.) for j in range(7)]+[(1,12,0,0,3.,1.)]
    edges=[(j,j+1) for j in range(6)]+[(0,12),(2,1)]
    raw=m.trace(obs,edges,2,[5,6],[[2.5,2.],[3.,2.5]])
    np.testing.assert_allclose(raw[0,:5,0],np.log([6,5,4,3,2]))
    np.testing.assert_equal(raw[0,5:],0)
    np.testing.assert_equal(raw[0],m.trace([o for o in obs if o[0]<=5],edges,2,[5],[[2.5,2.]])[0])
    np.testing.assert_allclose(raw[1,:6,0],np.log([7,6,5,4,3,2]))
    with np.testing.assert_raises(AssertionError):
        m.trace(obs,edges+[(12,2)],2,[5],[[2.5,2.]])


def reference(raw,count,k):
    t=-np.arange(count)/2
    train=np.column_stack([np.ones(count-k),t[k:]])
    normal=train.T@train+np.diag([0,25])
    beta=np.linalg.solve(normal,train.T@raw[k:count])
    query=np.array([1,t[:k].mean()])
    var=1/k+query@np.linalg.solve(normal,query)
    shift=(raw[:k].mean(0)-query@beta)/(.15*np.sqrt(var))
    noise=np.log1p(np.mean((raw[k:count]-train@beta)**2,axis=0)/.15**2)
    return np.clip(np.stack([shift,beta[1]/.03,noise]),-4,4)


def test_posterior_matches_direct_linear_solve():
    rng=np.random.default_rng(4130)
    raw=rng.normal(.2,.14,(5,97,2))
    n=np.array([5,6,17,51,97])
    for k in (1,2,4):
        expected=np.stack([reference(r,j,k) for r,j in zip(raw,n)])
        np.testing.assert_allclose(m.posterior(raw,n,k),expected,atol=2e-12)
        np.testing.assert_allclose(m.posterior(raw+[1.,2.],n,k),expected,atol=2e-12)


def test_recent_shock_and_history_ablation():
    raw=np.zeros((3,97,2))
    raw[:,0,0]=-.2
    raw[1,18:,0]=.6
    raw[2,18:,0]=-.6
    n=np.repeat(97,3)
    p=np.repeat(.2,3)
    # The sign of a raw step need not match a departure from the fitted line.
    shock=m.posterior(raw,n,1)[:,0,0]
    control=raw.copy()
    control[:,0,0]=0
    assert shock[0]<0 and (shock<m.posterior(control,n,1)[:,0,0]).all()
    for mode in ('short','minimal'):
        x=m.design(raw,n,p,mode)
        np.testing.assert_equal(x[0],x[1])
    joint=m.design(raw,n,p,'joint')
    assert joint.shape==(3,54) and not np.allclose(joint[0],joint[1])
    np.testing.assert_equal(m.design(raw,n,p,'shape'),0.)

