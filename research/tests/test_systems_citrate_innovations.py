"""1011. Verify auxiliary exclusion, restricted projection and calibration on synthetic data."""
import numpy as np
import pytest
from scripts import systems_citrate_innovations as m
from scripts import systems_citrate_innovations_score as score


def example():
    rng = np.random.default_rng(80)
    d = np.repeat(np.arange(7),[2,1,3,2,2,2,1])
    c = [rng.dirichlet(np.ones(width),len(d)+7) for width in (4,5,6,4,5,6,4)]
    c[0][1] = [1.,0.,0.,0.]
    c[1][-4] = [1.,0.,0.,0.,0.]
    return rng,d,c


def test_companion_kernel_cannot_see_its_own_target():
    rng,d,c = example()
    blocks = m.companions(c,d)
    assert len(blocks)==7
    Y,W,K,N = blocks[0]
    assert not W[1] and np.all(W[np.arange(len(d))!=1]>0.)
    assert K.shape==(len(d),len(d))
    np.testing.assert_allclose(np.diag(K),1.)
    assert np.min(np.linalg.eigvalsh(K))>=-1.e-12
    np.testing.assert_equal(blocks[1][1][d==3],np.zeros(2))
    c[0] = rng.dirichlet(np.ones(4),len(d)+7)
    other = m.companions(c,d)[0]
    np.testing.assert_allclose(K,other[2],atol=1.e-13)
    assert np.max(abs(Y-other[0]))>.01


def test_explicit_double_exclusion_and_no_refitting_on_the_receiver():
    rng,d,c = example()
    q = d==0
    inputs = m.companions(c,d)
    for Y,W,K,N in inputs:
        expect = np.zeros_like(Y)
        for i in np.flatnonzero(W):
            fit = (W>0)&~q&(d!=d[i])
            alpha = np.linalg.solve(K[np.ix_(fit,fit)]+np.diag(N[fit]),Y[fit])
            expect[i] = W[i]*(Y[i]-K[i,fit]@alpha)
        actual = m.discrepancy(d,q,Y,W,K,N)
        np.testing.assert_allclose(actual,expect,atol=1.e-11,rtol=0.)
    for x in c:
        x[np.r_[q,np.arange(7)==0]] = rng.dirichlet(np.ones(x.shape[1]),q.sum()+1)
    for old,new in zip(inputs,m.companions(c,d),strict=True):
        np.testing.assert_allclose(m.discrepancy(d,q,*old)[~q],m.discrepancy(d,q,*new)[~q],atol=1.e-11)
    Y,W,K,N = inputs[0]
    W[~q] = 0.
    np.testing.assert_allclose(m.discrepancy(d,q,Y,W,K,N),W[:,None]*Y)
    W[:] = 0.
    np.testing.assert_equal(m.discrepancy(d,q,Y,W,K,N),np.zeros_like(Y))


def test_projection_only_moves_free_channels_and_obeys_joint_capacities():
    starts = np.array([[.4,.1,.2,.3,0.,0.],[.3,.25,.1,.15,.2,0.]])
    free = np.array([True,False,True,False,True,False])
    wish = np.array([.5,.4,-.7,-.1,-.1,0.])
    np.testing.assert_allclose(m.restrict(starts,wish,free),[.1,0.,-.1,0.,0.,0.],atol=1.e-12)
    np.testing.assert_equal(m.restrict(starts,wish,free&False),np.zeros(6))
    np.testing.assert_equal(m.restrict(starts,wish,np.arange(6)==0),np.zeros(6))
    np.testing.assert_equal(m.restrict(starts,wish,np.arange(6)>=4),np.zeros(6))
    rng = np.random.default_rng(23)
    for _ in range(25):
        s = rng.dirichlet(np.ones(6),3)
        w = rng.normal(size=6)
        keep = rng.random(6)>.3
        v = m.restrict(s,w,keep)
        assert abs(v.sum())<1.e-12 and (s+v).min()>=-1.e-12 and np.all(v[~keep]==0.)
        # A common offset on every movable channel does not alter this projection.
        np.testing.assert_allclose(v,m.restrict(s,w+10.,keep),atol=1.e-12)


def test_pooled_fit_matches_normal_equations_and_robust_fit_is_bounded():
    rng,_,_ = example()
    Z = rng.normal(size=(11,4))
    Y = rng.normal(size=(10,6))
    weights = rng.random(10)
    weights /= weights.sum()
    X = Z[:-1]
    direct = np.linalg.solve(X.T@(weights[:,None]*X)+.25*np.eye(4),X.T@(weights[:,None]*Y))
    np.testing.assert_allclose(m.propose(Z,Y,weights,True),Z[-1]@direct,atol=1.e-12)
    assert np.isfinite(m.propose(Z,Y,weights,False)).all()
    np.testing.assert_equal(m.propose(Z,np.zeros_like(Y),weights,False),np.zeros(6))


def test_fold_is_masked_and_uses_same_proposal_for_both_capacities():
    rng,d,c = example()
    held = d==2
    mass = rng.uniform(.03,.20,len(d))
    bank = rng.dirichlet(np.ones(6),(len(d),6))*mass[:,None,None]
    nested = bank.copy()
    nested[held] = np.nan
    bank[~held] = np.nan
    y = rng.dirichlet(np.ones(6),len(d))*mass[:,None]
    y[held] = np.nan
    inp = m.companions(c,d)
    a,_,_ = m.anchor(d,held,nested,bank,y)
    delta = np.zeros(6)
    delta[0],delta[1] = -.00001,.00001
    previous = (a[held]+delta)*mass[held,None]
    delta = np.broadcast_to(delta,previous.shape)
    out,change,proposal,X,free,check = m.fit(d,held,nested,bank,y,inp,previous,delta)
    assert out.shape==change.shape==(8,3,6) and proposal.shape==(8,6)
    np.testing.assert_allclose(out.sum(2),np.tile(mass[held],(8,1)),atol=1.e-11)
    np.testing.assert_allclose(check,a[held]*mass[held,None],atol=1.e-11)
    np.testing.assert_equal(free,np.arange(6)>1)
    np.testing.assert_equal(change[-1,:,:2],np.zeros((3,2)))
    np.testing.assert_allclose(proposal[[0,1]],np.tile(proposal[-1],(2,1)))
    np.testing.assert_allclose(out[-1],previous+change[-1]*mass[held,None],atol=1.e-11)
    assert X.shape==(7,sum(p.shape[1]-1 for p in c))
    y[held] = 0.
    with pytest.raises(ValueError):
        m.fit(d,held,nested,bank,y,inp,previous,delta)


def test_registry_and_control_coverage():
    assert len(score.REFERENCES)==23
    assert score.REFERENCES[-2:]==['thresholds1009','thresholds1009/no_deletions']
    assert m.NAMES[-1]=='innovations1011'
    assert len(set(m.NAMES))==8
    assert m.MODES[:4]==('unrestricted','replace','paired','displaced')
