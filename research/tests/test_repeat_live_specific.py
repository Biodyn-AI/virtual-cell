import numpy as np
import pytest
from scipy.special import expit,logit
from scripts.repeat_live_specific import METHODS,augmented,inputs,forecasts,memberships
from scripts.repeat_live_odds import forecasts as previous

def example():
    rng=np.random.default_rng(503)
    h=np.repeat(np.arange(24,48,2),9)
    f=np.tile(np.repeat([0,1,2],3),12)
    z=rng.uniform(.01,.36,(len(h),6))
    z[:,:2]=np.repeat(z[::3,:2],3,axis=0)
    birth=rng.integers(2,size=len(h))
    y=rng.integers(2,size=len(h)//2)
    return z,birth,h,f,np.arange(len(h)),y



def test_each_offset_and_original_columns():
    from scripts.repeat_live_odds import inputs as original
    z,*_=example()
    z[0,:]=[0.,1.,0.,1.,.3,.7]
    delta=logit(z[:,1].clip(.00001,.99999))-logit(z[:,0].clip(.00001,.99999))
    x=inputs(z)
    np.testing.assert_array_equal(x[:,:6],original(z))
    for j in range(4):
        for k,r in enumerate([.5,1.]):
            expected=expit(logit(z[:,j+2].clip(.00001,.99999))+r*delta)
            np.testing.assert_allclose(x[:,6+4*k+j],expected,atol=1.e-14,rtol=0.)


@pytest.mark.parametrize('reverse',[False,True])
def test_augmented_weighted_error_against_direct_scenarios(reverse):
    z,b,h,f,ix,y=example()
    f[0]=9
    n=len(y)
    m=np.eye(2)[b[:n]]
    scenarios=(.5,1.,1.,2.)
    x,g,event,group=augmented(z[:n],m,y,f[:n],scenarios,reverse)
    assert len(np.unique(group))==4*4
    expected=[]
    observed=[]
    for i,ratio in enumerate(scenarios):
        shift=logit(z[:n,1])-logit(z[:n,0])+np.log(1./ratio if reverse else ratio)
        prob=expit(logit(z[:n,2:])+shift[:,None])
        for j,record in enumerate(np.unique(f[:n])):
            keep=group==j*len(scenarios)+i
            wt=(f[:n]==record)*np.where(y,ratio,1.)
            expected.append(np.average((prob-y[:,None])**2,axis=0,weights=wt))
            observed.append(((x[keep,-4:]-event[keep,None])**2).mean(0))
            np.testing.assert_allclose(g[keep].mean(0),np.average(m,weights=wt,axis=0))
    np.testing.assert_allclose(observed,expected,atol=1.e-14,rtol=0.)


def test_nested_replay_and_subsets():
    z,b,h,f,ix,y=example()
    ref,_=previous(z,b,h,f,y)
    p,stats=forecasts(z,b,h,f,y)
    np.testing.assert_allclose(stats['nested'],ref[:,-1],atol=1.e-12,rtol=0.)
    assert len(set(METHODS))==11 and p.shape==(54,11)
    assert stats['maximum_gap']<1.e-6
    v=inputs(z[54:])
    s=z[54:,[3,5]].mean(1)
    groups=memberships(b[54:],s/(s+z[54:,0]))
    for tag,extra in [('half',[6,7,8,9]),('full',[10,11,12,13]),
                      ('tree',[6,7,10,11]),('timing',[8,9,12,13]),('joint',list(range(6,14)))]:
        key='specific_'+tag
        w=stats['weights'][key]
        raw=v[:,list(range(6))+extra]
        np.testing.assert_allclose((groups@w*raw).sum(1),p[:,METHODS.index(key)],atol=1.e-12)


def test_zero_events_and_boundary_inputs():
    z,b,h,f,ix,y=example()
    z[::4]=0
    z[1::4]=1
    p,_=forecasts(z,b,h,f,y*0)
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1


def test_isolation_and_permutations():
    z,b,h,f,ix,y=example()
    p,_=forecasts(z,b,h,f,y)
    perm=np.r_[np.arange(54)[::-1],np.arange(54,108)[::-1]]
    q,_=forecasts(z[perm],b[perm],h[perm],f[perm],y[::-1])
    np.testing.assert_allclose(q,p[::-1],atol=1.e-10,rtol=0.)
    z[-3:]=.25
    q,_=forecasts(z,b,h,f,y)
    np.testing.assert_allclose(q[:-3],p[:-3],atol=1.e-13,rtol=0.)


def test_refuse_future_labels_and_invalid_times():
    z,b,h,f,ix,y=example()
    with pytest.raises(ValueError):forecasts(z,b,h,f,np.r_[y,1])
    h[-2]=48
    with pytest.raises(ValueError):forecasts(z,b,h,f,y)
