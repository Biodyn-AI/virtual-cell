"""1004. Literal block covariance and checks of both sides of each donor split."""
import numpy as np
import pytest

from scripts import systems_citrate_disagreement as m
from scripts import systems_citrate_disagreement_score as score


def test_context_and_reference_discrepancy_exclude_the_tumor_answer():
    rng = np.random.default_rng(16)
    d = np.array([3,5,3,7,5,3])
    def specimen(n):
        spectra = [rng.dirichlet(np.ones(k),n) for k in (4,5,6,4,5,6,4)]
        return np.column_stack([*spectra[:2],rng.uniform(.4,.99,n),*spectra[2:]])
    q = specimen(len(d))
    ref = specimen(3)[np.unique(d,return_inverse=True)[1]]
    known = rng.dirichlet(np.ones(6),3)[np.unique(d,return_inverse=True)[1]]*(1.-ref[:,9,None])
    def generate(t):
        full = np.column_stack([q,np.zeros((6,3)),q-ref,np.zeros((6,3)),t])
        return m.inputs(m.prior.unpack(d,full,[4]))
    context,r = generate(known)
    np.testing.assert_allclose(context[:,:4],np.sqrt(q[:,:4]/7.))
    np.testing.assert_allclose(context[:,4:8],(np.sqrt(q[:,:4])-np.sqrt(ref[:,:4]))/np.sqrt(7.))
    np.testing.assert_allclose(context[:,-1],.25*np.log(1.-q[:,9]+.02))
    np.testing.assert_allclose(r.sum(1),0.,atol=1.e-12)
    z,r2 = generate(known[:,::-1])
    np.testing.assert_equal(context,z)
    np.testing.assert_allclose(r-r2,(known-known[:,::-1])/(1.-ref[:,9,None]),atol=1.e-13)


def test_posterior_matches_literal_covariance_and_zero_variance():
    rng = np.random.default_rng(210)
    n = 5
    U = rng.normal(size=(8,6,7))
    U -= U.mean(1,keepdims=True)
    U[-1] = 0.
    z = rng.normal(size=(8,4))
    W = np.array([.3,.15,.15,.2,.2])
    h = sum(W[i]*W[j]*np.sum((z[i]-z[j])**2) for i in range(n) for j in range(n))
    s = .25+.75*np.exp(-np.sum((z[:,None]-z[None,:])**2,axis=2)/h)
    np.testing.assert_allclose(m.similarity(z,W),s)
    def block(i,j):
        return s[i,j]*(U[i]@U[j].T)
    for constant in [True,False]:
        A = np.block([[block(i,j) for j in range(n)] for i in range(n)])
        for i in range(n):
            key = slice(6*i,6*i+6)
            A[key,key] += (np.eye(6)/6 if constant else (np.eye(6)/6+block(i,i))/2)/(4*W[i])
        gain,support = m.posterior(U,s,W*4,constant)
        assert np.all((support>=0.)&(support<=1.))
        for i in range(n,len(U)):
            cross = np.hstack([block(i,j) for j in range(n)])
            L = cross@np.linalg.inv(A)
            np.testing.assert_allclose(gain[i-n],L,atol=1.e-10)
            fraction = np.trace(L@cross.T)/np.trace(block(i,i)) if i<7 else 0.
            np.testing.assert_allclose(support[i-n],fraction,atol=1.e-12)
    np.testing.assert_allclose(m.similarity(np.ones((8,3)),W),1.)


def example():
    rng = np.random.default_rng(1425)
    d = np.array([9,1,1,3,2,9,3,2,2,4,5,5])
    n = len(d)
    m = rng.uniform(.04,.3,n)
    held = d==9
    y = rng.dirichlet(np.ones(6),n)*m[:,None]
    bank = rng.dirichlet(np.ones(6),(n,6))*m[:,None,None]
    x = rng.normal(size=(n,9))
    r = rng.normal(size=(n,6))
    r -= r.mean(1,keepdims=True)
    nested = bank.copy()
    nested[held] = np.nan
    y[held] = np.nan
    return held,d,nested,bank,y,x,r


def test_fit_uses_only_excluded_predictions_and_all_controls():
    held,d,nested,outer,y,z,r = example()
    p,baseline,gain,delta = m.fit(held,d,nested,outer,y,z,r)
    assert p.shape==(8,2,6) and gain.shape==(8,2) and delta.shape==p.shape
    mass = outer[held,0].sum(1)
    np.testing.assert_allclose(p.sum(2),np.tile(mass,(8,1)),atol=1.e-12)
    np.testing.assert_allclose(p[-1],mass[:,None]*m.base.project(baseline/mass[:,None]+gain[-1,:,None]*delta[-1]))
    np.testing.assert_allclose(delta[-1],delta[3])
    np.testing.assert_allclose(gain[-1],gain[3])
    assert np.min(p)>=0. and np.min(gain)>0. and np.max(gain)<1.
    outer[~held] = np.nan
    np.testing.assert_equal(m.fit(held,d,nested,outer,y,z,r)[0],p)
    r[held] *= -1.
    q = m.fit(held,d,nested,outer,y,z,r)[0]
    np.testing.assert_allclose(q[0],p[0],atol=1.e-14)
    assert abs(q[-1]-p[-1]).max()>1.e-6
    nested[held] = outer[held]
    with pytest.raises(ValueError):
        m.fit(held,d,nested,outer,y,z,r)
    nested[held] = np.nan
    y[held] = outer[held,0]
    with pytest.raises(ValueError):
        m.fit(held,d,nested,outer,y,z,r)
    held[0] = False
    with pytest.raises(ValueError):
        m.fit(held,d,nested,outer,y,z,r)


def test_answer_aware_limits_are_separate_and_pool_in_correct_order():
    d = np.array([1,1,3])
    err = np.zeros((3,8,6))
    err[:,:,:2] = np.array([[0.,2.],[2.,0.],[1.,1.]])[:,[0,1]*4,None]*np.array([.1,-.1])
    estimators = score.oracle(d,err,err[:,0])
    np.testing.assert_allclose(estimators['person'],[.1,.1])
    np.testing.assert_allclose(estimators['tumor'],[0.,.1])
    np.testing.assert_allclose(estimators['field'],[0.,.1])
    assert len(score.REFERENCES)==19 and score.REFERENCES[-1]=='kriging999'
