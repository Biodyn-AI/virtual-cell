"""No future information, invariant motion, and a literal pilot optimizer."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scripts import repeat_live_vectors as study


def test_supported_rotation_reflection_and_common_drift():
    rng=np.random.default_rng(16)
    v=rng.normal(size=(28,4,2))
    field=np.arange(28)%2
    hour=24+np.arange(28)%4//2
    clean=study.remove_drift(v,field,hour)
    for i in range(len(v)):
        peers=(field==field[i])&(hour==hour[i])&(np.arange(len(v))!=i)
        np.testing.assert_allclose(clean[i],v[i]-v[peers].mean(0))
    transformed=(v+rng.normal(size=(1,4,2)))@np.array([[.6,.8],[.8,-.6]])
    np.testing.assert_allclose(study.motion(clean),
        study.motion(study.remove_drift(transformed,field,hour)),atol=2.e-14)
    v[hour==25]=0.
    np.testing.assert_array_equal(study.remove_drift(v,field,hour)[hour==24],clean[hour==24])


def test_small_group_and_reversal():
    v=np.zeros((4,4,2))
    v[0,:,1]=[1,-1,1,1]
    h=np.full(4,24)
    np.testing.assert_array_equal(study.remove_drift(v,h,h),v)
    a=study.motion(v)
    np.testing.assert_array_equal(a[1:],0.)
    np.testing.assert_allclose(a[0],[*([np.log(5.)]*4),-1/1.0025,-1/1.0025,1/1.0025,
                                       np.log(9.),np.log(9.),0.])


def test_disjoint_reassignment():
    f=np.array([0,2,0,2,2,2])
    h=np.array([2,4,2,2,4,4])
    a=np.arange(6)
    np.testing.assert_array_equal(study.rotate(a,f,h),[2,5,0,3,1,4])


def test_optimization_against_direct_scipy():
    rng=np.random.default_rng(315)
    f=np.repeat([1,2,3],[30,40,16])
    z=rng.uniform(size=(86,7))
    z[:,-1]=2.
    p=rng.uniform(.03,.7,86)
    y=rng.binomial(1,p)
    n=64
    forecast,state=study.adjust(z,p,y[:n],f[:n],64.)
    wt=np.array([1./np.sum(f[:n]==k) for k in f[:n]])
    wt*=n/wt.sum()
    center=np.average(z[:n],axis=0,weights=wt)
    sd=np.sqrt(np.average((z[:n]-center)**2,axis=0,weights=wt)).clip(1.e-6)
    x=np.column_stack([np.ones(86),((z-center)/sd).clip(-4,4)])
    def target(b):
        eta=x[:n]@b+np.log(p[:n]/(1.-p[:n]))
        return wt@(np.logaddexp(0.,eta)-y[:n]*eta)+32.*b@b
    best=minimize(target,np.zeros(8),method='BFGS')
    np.testing.assert_allclose(best.x,state['coef'],atol=1.e-6)
    np.testing.assert_allclose(forecast,expit(np.log(p[n:]/(1-p[n:]))+x[n:]@best.x),atol=1.e-6)


def test_offset_cap_and_pilot_scaling():
    rng=np.random.default_rng(12)
    z=rng.normal(size=(68,4))
    f=np.arange(60)%3
    y=rng.integers(0,2,60)
    p=np.array([0.,1.]*34)
    q,state=study.adjust(z,p,y,f,16.)
    z[60:]*=1.e7
    _,state2=study.adjust(z,p,y,f,16.)
    np.testing.assert_array_equal(state['coef'],state2['coef'])
    assert (q>0).all() and (q<1.).all()


def test_forward_prior_uses_only_completed_labels():
    h=np.arange(2,47,2)
    y=h%6==0
    grid=np.array([24,36,48])
    prior=np.full((3,10),.3)
    p=study.anchor(prior,h,y,grid)
    for i,t in enumerate(grid):
        m=y[h<t].sum()
        b=y[h<t].mean()
        assert p[i]==(m*.3+16*b)/(m+16)
    y[h>=24]=~y[h>=24]
    assert p[0]==study.anchor(prior,h,y,grid)[0]
