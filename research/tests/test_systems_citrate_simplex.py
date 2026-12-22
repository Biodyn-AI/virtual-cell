"""Small direct solutions before the 1029 historical run."""
import numpy as np
from scipy.optimize import linprog
from scripts import systems_citrate_simplex as m
from scripts import systems_citrate_simplex_proper as p


def test_allocate_and_ties():
    x=np.eye(6)
    np.testing.assert_allclose(m.allocate(x,np.ones(6)/6.),1./6.)
    np.testing.assert_allclose(m.allocate(x,np.array([.55,.09,.09,.09,.09,.09])),x[0])
    rng=np.random.default_rng(42)
    for n in (3,15):
        samples=rng.dirichlet(np.ones(6),n)
        w=rng.dirichlet(np.ones(n))
        # LP with one nonnegative slack for every coordinate and sample.
        A=np.tile(np.eye(6),(n,1))
        I=np.eye(n*6)
        problem=linprog(np.r_[np.zeros(6),np.repeat(w,6)],A_ub=np.block([[A,-I],[-A,-I]]),
          b_ub=np.r_[samples.flatten(),-samples.flatten()],A_eq=np.r_[np.ones(6),np.zeros(n*6)][None],
          b_eq=[1.],method='highs',options={'threads':1})
        out=m.allocate(samples,w)
        assert np.min(out)>=0 and abs(out.sum()-1)<1.e-12
        np.testing.assert_allclose(problem.fun,w@np.abs(samples-out).sum(1),atol=1.e-11)


def test_log_space_identity_and_support():
    x=np.eye(6)
    for offset in (.01,.001):
        np.testing.assert_allclose(m.restore(m.logshare(x,offset),offset),x,atol=1.e-12)
        extreme=m.restore(1.e3*x,offset)
        assert np.min(extreme)>=0
        np.testing.assert_allclose(extreme.sum(1),1.)


def test_deletion_equals_direct_refits():
    rng=np.random.default_rng(29)
    d=np.array([0,0,1,1,1,2,3,3])
    z=rng.normal(size=(8,6))
    F=rng.normal(size=(10,5))
    K=F@F.T
    penalty=np.array([(d==i).sum() for i in d])
    center,noise=m.regression(d,K,z)
    def fitted(mask):
        return K[:,np.flatnonzero(mask)]@np.linalg.solve(
            K[:8,:8][mask][:,mask]+np.diag(penalty[mask]),z[mask])
    np.testing.assert_allclose(center,fitted(d>=0)[8:])
    direct=np.stack([z[j]-fitted(d!=i)[j] for j,i in enumerate(d)])
    np.testing.assert_allclose(noise,direct-np.average(direct,axis=0,weights=1./penalty),atol=1.e-12)


def test_empirical_crps():
    x=np.array([.1,.4,.7])
    w=np.array([.2,.3,.5])
    y=.55
    observed=p.empirical(np.tile(x[:,None],(1,6)),w,np.full(6,y))
    expected=w@abs(x-y)-.5*w@abs(x[:,None]-x)@w
    np.testing.assert_allclose(observed[0],expected)
    np.testing.assert_allclose(observed[1:],1.)
    np.testing.assert_allclose(p.empirical(x[[0],None],np.ones(1),np.array([y]))[0],.45)


def test_student_crps_by_direct_integral():
    from scipy.integrate import quad
    from scipy.stats import t
    width=np.linspace(.03,.25,5)
    mu=np.linspace(.0,.4,5)
    w=np.array([.4,.2,.1,.1,.2])
    sample=p.student(12,np.array([.13]),mu[:,None],width[:,None],w[:,None])
    def cdf(x):
        return w@t.cdf((x-mu)/width,12)
    truth=quad(lambda x:cdf(x)**2,-np.inf,.13)[0]+quad(lambda x:(1.-cdf(x))**2,.13,np.inf)[0]
    np.testing.assert_allclose(sample[0,-1,0],truth,atol=1.e-10)


def test_all_designated_competitors():
    from scripts import systems_citrate_simplex_score as test
    assert len(set(m.NAMES))==8 and m.NAMES[-1]=='simplex1029'
    assert len(test.REFERENCES)==29 and test.REFERENCES[-2:]==['dispersion1027','dispersion1027/constant']
    assert len(p.METHODS)==15 and len(set(p.METHODS))==15


def test_degenerate_spectrum_and_no_query_outcomes():
    import pytest
    np.testing.assert_allclose(m.allocate(np.ones((4,6))/6,np.ones(4)/4),np.ones(6)/6)
    rng=np.random.default_rng(42)
    d=np.repeat(np.arange(5),2)
    h=d==1
    inputs=rng.normal(size=(10,20))
    bank=rng.dirichlet(np.ones(6),(10,6))
    A=rng.dirichlet(np.ones(6),10)
    y=rng.dirichlet(np.ones(6),10)
    with pytest.raises(ValueError):
        m.fit(d,h,inputs,bank,np.ones(10),A,y)
    y[h]=np.nan
    pred,w,s=m.fit(d,h,inputs,bank,np.ones(10),A,y)
    np.testing.assert_allclose(pred.sum(2),1.)
    np.testing.assert_allclose(w.sum(2),1.)
    np.testing.assert_allclose(s.sum(3),1.)
    assert s.min()>=0 and pred.min()>=0 and w.min()>0
