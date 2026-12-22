"""Bayesian network checks with exact Gaussian posteriors."""
import numpy as np
from scipy import sparse
from scipy.special import softmax

from vhcell.systems_elongation import condition
from vhcell.systems_setpoint import design, fit, ridge, response


def toy():
    mean=np.array([[0.,.1,.2],[0.,-.1,-.1],[0.,0.,0.]])
    kernel=np.array([[0.,0.,0.],[0.,1.,.4],[0.,.4,1.]])
    op=np.tile(np.array([[0,.5,.5],[0,.8,0]]),(3,1,1))
    noise=np.tile(np.array([[.2,.03],[.03,.12]]),(3,1,1))
    y=np.array([[.6,.4],[np.nan,-.8],[np.nan,np.nan]])
    return mean,kernel,op,y,noise


def test_network_normalization_and_signed_contributions():
    raw=sparse.csr_matrix([[2.,-3,0],[1.,0,0],[0.,0,0]])
    groups=sparse.csr_matrix([[1.,0],[1,1],[0,1]])
    x=design((raw,groups,groups),'setpoint')
    assert x.shape==(3,6)
    assert x[0,1]<0 and x[0,0]>0
    np.testing.assert_allclose(x.multiply(x).sum(1).A.ravel(),
                               [.12**2+.01,.12**2+.01,.01])
    np.testing.assert_allclose(design((raw,groups,groups),'no_shared').toarray(),np.zeros((3,0)))
    np.testing.assert_allclose(design((raw,groups,groups),'tf_only').toarray(),x[:,:2].toarray())
    np.testing.assert_allclose(design((raw,groups,groups),'groups_only').toarray(),x[:,2:].toarray())


def test_rank_one_decomposition_matches_full_posterior():
    m,k,h,y,r=toy()
    d=np.array([0.,.5,1.])
    x=sparse.csr_matrix([[.3],[.4],[-.7]])
    posterior=fit(m,k,h,y,r,x,d,'setpoint')
    shared=x@posterior['beta']
    assert shared[2]!=0
    np.testing.assert_allclose(posterior['starts'][2],shared[2]*d)
    np.testing.assert_allclose(posterior['probability'].sum(1),1.)
    assert np.diff(posterior['objective']).min()>=-1.e-10
    assert len(posterior['objective'])==16
    for i in [0,1]:
        ix=np.isfinite(y[i])
        predictions,logp=[],[]
        for s,ps in [(.12,.9),(.8,.1)]:
            for a,pa in [(.08,.85),(.45,.15)]:
                gram=k*s*s+np.outer(d,d)*a*a
                prior=m[i]+d*shared[i]
                op=h[i,ix]
                v=op@gram@op.T+r[i][np.ix_(ix,ix)]
                residual=y[i,ix]-op@prior
                dual=np.linalg.solve(v,residual)
                logp.append(np.log(ps*pa)-.5*(np.linalg.slogdet(v)[1]+residual@dual))
                predictions.append(prior+gram@op.T@dual)
        np.testing.assert_allclose(posterior['probability'][i],softmax(logp),rtol=1.e-11)
        np.testing.assert_allclose(posterior['starts'][i],softmax(logp)@predictions,atol=1.e-11)


def test_no_setpoint_is_the_original_gaussian_model():
    m,k,h,y,r=toy()
    expected,prob=condition(m,k,h,y,r,'elongation')
    got=fit(m,k,h,y,r,sparse.eye(3,format='csr'),np.zeros(3),'no_durable')
    np.testing.assert_allclose(got['starts'],expected,atol=2.e-13)
    np.testing.assert_allclose(got['probability'][:,2:].sum(1),prob)
    only=fit(m,k,h,y,r,sparse.eye(3,format='csr'),np.arange(3.)/2,'no_transient')
    np.testing.assert_allclose(only['transient'],0.)


def test_weighted_ridge_matches_dense_with_empty_row():
    mat=np.array([[1.,-.3,0],[0,0,0],[1,.2,0],[0.,1.,-1.]])
    w=np.array([2.,.2,0.,.7])
    t=np.array([-.4,1.2,0.,.3])
    beta,err=ridge(sparse.csr_matrix(mat),w,t)
    assert err<1.e-7
    np.testing.assert_allclose(beta,np.linalg.solve(np.eye(3)+mat.T@(w[:,None]*mat),mat.T@t))
    assert not ridge(sparse.csr_matrix(mat),w,t*0)[0].any()


def test_decay_control_changes_future_only():
    t=np.array([0.,20.,60.,240.,600.,1680.])
    step=response(t,'setpoint')
    assert step[0]==0. and step[1]>0. and step[-1]>.99
    np.testing.assert_equal(response(t,'decay_6h')[:4],step[:4])
    np.testing.assert_allclose(response(t,'decay_6h')[4],step[4]/2)
    np.testing.assert_allclose(response(t,'decay_day')[5],step[5]/2)
    np.testing.assert_equal(response(t,'no_durable'),0.)
