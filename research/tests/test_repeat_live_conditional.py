"""Brute-force matched comparisons, independent optimizer and causal checks."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scripts.repeat_live_conditional import pairs,weighting,train,reorder,logodds,issue,NAMES


def fixture():
    rng=np.random.default_rng(352)
    f=np.repeat([0,5],[24,12])
    h=np.tile(np.repeat([24.,26.],6),3)
    y=(np.arange(36)%7==1)&((f==0)|(h==26))
    y[-1]=True
    p=rng.choice([.2,.35,.4],len(h))
    z=rng.uniform(.01,.95,size=(len(h),10))
    return z,p,f,h,y


def test_pairs_and_comparison_weights():
    z,p,f,h,y=fixture()
    left,right,uniform,hard=pairs(f,h,y,p)
    expected={(i,j) for i in np.flatnonzero(y) for j in np.flatnonzero(~y)
              if f[i]==f[j] and h[i]==h[j]}
    assert set(zip(left,right))==expected and len(expected)==len(left)
    for i in np.unique(left):
        take=left==i
        n=take.sum()
        risk=p[right[take]]
        np.testing.assert_allclose(uniform[take],1/n)
        q=np.array([max(0.,min(1.,(.1*n-sum(risk>r))/sum(risk==r))) for r in risk])
        np.testing.assert_allclose(hard[take],.5/n+.5*q/(n*.1))
    w=weighting(f[left],h[left],uniform,hard,'rank_recordings')
    np.testing.assert_allclose(w[f[left]==0].sum(),w[f[left]==5].sum())
    recent=weighting(f[left],h[left],uniform,hard,'rank_recent')
    np.testing.assert_allclose(recent.sum(),uniform.sum())
    np.testing.assert_allclose(recent/uniform,(2.**(h[left]/12))*(recent[0]/uniform[0])/(2.**(h[left[0]]/12)))


def test_solver_against_literal_loss():
    z,p,f,h,y=fixture()
    x=logodds(z)
    offset=logodds(p)
    coef,note=train(z,p,f,h,y)
    assert note['events']==y.sum()
    for name in ['conditional_order','rank_weak','rank_strong','rank_legacy','rank_point']:
        ridge={'rank_weak':3.2,'rank_strong':320.}.get(name,32.)
        dim={'rank_legacy':7,'rank_point':11}.get(name,10)
        def cost(w):
            s=offset+x[:,:min(dim,10)]@w[:10]
            value=.5*ridge*(w@w)
            if name=='rank_point':
                return value+np.logaddexp(0.,(1.-2*y)*(s+w[-1])).sum()
            for i in np.flatnonzero(y):
                others=(f==f[i])&(h==h[i])&~y
                if others.any():
                    value+=np.logaddexp(0.,s[others]-s[i]).mean()
            return value
        expected=minimize(cost,np.zeros(dim),method='BFGS',tol=1.e-9)
        np.testing.assert_allclose(coef[name],expected.x,atol=2.e-6,rtol=0.)


def test_image_multisets_and_no_future_dependency():
    p=np.array([.4,.1,.7,.9,.2,.6,.3,.5])
    score=np.array([.2,.1,.3,.1,.2,.5,.5,.2])
    f=np.array([0,2,0,0,2,0,0,0])
    h=np.array([1.,1.,1.,1.,1.,2.,2.,2.])
    q=reorder(p,score,f,h)
    np.testing.assert_allclose(q,[.7,.1,.9,.4,.2,.6,.5,.3])
    np.testing.assert_array_equal(q[:5],reorder(p[:5],score[:5],f[:5],h[:5]))
    np.testing.assert_array_equal(p,reorder(p,np.ones(len(p)),f,h))


def test_prediction_without_labels():
    z,p,f,h,y=fixture()
    coef,_=train(z,p,f,h,y)
    out=issue(z,p,p/2,f,h,coef)
    assert out.shape==(len(z),len(NAMES))
    row=coef['rank_point']
    np.testing.assert_allclose(out[:,NAMES.index('rank_probability')],expit(logodds(p)+logodds(z)@row[:-1]+row[-1]))
    for k in np.unique(f):
        for t in np.unique(h):
            ids=(f==k)&(h==t)
            np.testing.assert_array_equal(np.sort(out[ids,-1]),np.sort(p[ids]))
            np.testing.assert_array_equal(out[ids,-1],issue(z[ids],p[ids],p[ids]/2,f[ids],h[ids],coef)[:,-1])
    assert np.isfinite(logodds(np.array([0.,1.]))).all()
