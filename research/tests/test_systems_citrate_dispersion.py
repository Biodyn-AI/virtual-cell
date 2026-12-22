"""Small checks before opening the historical 1027 inputs."""
import numpy as np
import pytest
from scipy.special import stdtr
from scripts import systems_citrate_dispersion as model


def test_equal_means_with_nonzero_noise():
    a=np.array([.1,.2,.3,.1,.2,.1])
    center=np.broadcast_to(a,(2,5,6))
    scale=np.linspace(.001,.3,60).reshape(center.shape)
    fit=model.allocate(center,scale,np.ones((5,6))*.2,13)
    np.testing.assert_allclose(fit,center[:,0],atol=2e-12)


def test_pinned_channel():
    means=np.array([[[-1.,.1,.2,.2,.3,.2]]])
    out=model.allocate(means,np.ones_like(means)*.1,np.ones((1,6)),9)
    np.testing.assert_allclose(out[0],[0.,.1,.2,.2,.3,.2],atol=1.e-12)


def test_kkt_and_heterogeneous_mixture():
    rng=np.random.default_rng(42)
    center=rng.normal(.115,.18,(4,5,6))
    scale=.02+rng.random((4,5,6))*.12
    w=rng.dirichlet(np.ones(5),6).T
    fit=model.allocate(center,scale,w,18)
    np.testing.assert_allclose(fit.sum(1),1.,atol=1.e-12)
    cdf=(w*stdtr(18,(fit[:,None]-center)/scale)).sum(1)
    for x,g in zip(fit,cdf,strict=True):
        assert x.min()>=0 and np.ptp(g[x>1.e-10])<1.e-10
        assert min(g)>=max(g[x>1.e-10])-1.e-10


def test_scale_laws_and_training_only_normalization():
    rng=np.random.default_rng(96)
    bank=rng.dirichlet(np.ones(6),(6,6))
    m=np.linspace(.01,.5,6)
    train=np.arange(6)<4
    s=model.laws(bank,m,train)
    assert s.shape==(6,5,6) and s.min()>0
    np.testing.assert_allclose((s[train]**2).mean(0),1.)
    np.testing.assert_allclose(s[:,0],1.)
    np.testing.assert_allclose(s[3,1]/s[2,1],(m[2]+.02)/(m[3]+.02))
    bank[~train]=1./6
    m[~train]=.8
    np.testing.assert_array_equal(model.laws(bank,m,train)[train],s[train])


def test_scalar_posterior():
    h=np.array([False,True])
    a=np.ones((1,6))/6
    s=np.ones((2,5,6))
    C=np.array([[2.,.5],[.5,1.]])
    z=np.array([[.2,-.2,0.,0.,0.,0.]])
    center,spread,w=model.predict(C,h,s,a,z,1)
    np.testing.assert_allclose(center[0,2],a[0]+.25*z[0])
    np.testing.assert_allclose(spread[0,2]**2,.875*(.25+.5*z[0]**2)/5.)
    np.testing.assert_allclose(w,.2)


def test_complete_donor_omission_and_row_consistency():
    rng=np.random.default_rng(234)
    d=np.repeat(np.arange(6),2)
    h=d==4
    x=rng.normal(size=(len(d),15))
    s=rng.dirichlet(np.ones(6),(len(d),6))
    truth=rng.dirichlet(np.ones(6),len(d))
    priors=rng.dirichlet(np.ones(6),len(d))
    m=rng.uniform(.04,.4,len(d))
    with pytest.raises((ValueError,AssertionError,RuntimeError)):
        model.fit(d,h,x,s,m,priors,truth)
    truth[h]=np.nan
    pred,weights,center,spread=model.fit(d,h,x,s,m,priors,truth)
    assert pred.shape==(8,2,6) and weights.shape==(5,6)
    assert spread.shape==center.shape==(2,5,6)
    assert np.min(spread)>0 and pred.min()>=0
    np.testing.assert_allclose(pred.sum(2),1.,atol=1.e-12)
    np.testing.assert_allclose(weights.sum(0),1.)
    np.testing.assert_allclose(pred[1,0]-priors[h][0],pred[1,1]-priors[h][1],atol=1.e-12)
    bad=h.copy()
    bad[np.flatnonzero(h)[0]]=False
    with pytest.raises((ValueError,AssertionError,RuntimeError)):
        model.fit(d,bad,x,s,m,priors,truth)


def test_contest_integrity():
    from scripts import systems_citrate_dispersion_score as score
    assert len(model.NAMES)==len(set(model.NAMES))==8
    assert len(score.REFERENCES)==27 and set(score.REFERENCES).isdisjoint(model.NAMES)
    assert score.REFERENCES==score.prior_test.REFERENCES+['reallocation1018','reallocation1018/pooled']
    assert model.NAMES[-1]=='dispersion1027'
    n=len(score.REFERENCES)
    d=np.array([0,0,1,2])
    err=np.zeros((len(d),n+8,6))
    names,loss,group=score.extend(d,score.REFERENCES,model.NAMES,err)
    assert loss.shape==(3,8+3*(8*n+28))
    assert names[-1]==model.NAMES[-1]
    assert len(group['controls'])==70 and len(group['own'])==3*(n+7)
    # The seven control labels share the nominee's prefix. Match complete terms.
    for i in group['eligible']:
        assert names[i]!=model.NAMES[-1] and not names[i].endswith(' | dispersion1027)')
    assert all(names[i].endswith(' | dispersion1027)') for i in group['own'])
