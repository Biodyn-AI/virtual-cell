import numpy as np
import pytest
from scipy.special import expit
from scripts.repeat_live_synchrony import METHODS,features,rotate,fit,forecasts


def example():
    rng=np.random.default_rng(487)
    t=np.repeat(np.arange(24,48,2),9)
    f=np.tile(np.repeat([0,1,2],3),12)
    z=rng.uniform(.01,.36,(len(t),4))
    z[:,:2]=np.repeat(z[::3,:2],3,axis=0)
    x=np.zeros((len(t),8))
    x[:,0]=t
    x[:,1]=rng.integers(2,20,len(t))
    x[:,2]=rng.integers(2,size=len(t))
    tag=rng.integers(3,size=len(t))*x[:,2]
    x[:,5]=tag==1
    x[:,6]=tag==2
    x[:,7]=x[:,6]*rng.integers(0,8,len(t))
    y=rng.integers(2,size=len(t)//2)
    return z,x,f,np.arange(len(t)),y


def test_age_and_split_boundaries():
    x=np.zeros((5,8))
    x[:,1]=[24,7.99,8.,15.99,16.]
    x[:,2]=[0.,1.,1.,1.,1.]
    x[1,5]=1.
    x[2:4,6]=1.
    x[2:4,7]=[2.,2.01]
    age,sister=features(x)
    np.testing.assert_array_equal(age,np.eye(4)[[0,1,2,2,3]])
    np.testing.assert_array_equal(sister,np.vstack([np.zeros(3),np.eye(3),np.zeros(3)]))


def test_wraparound_within_recording_and_image():
    ids=np.array([9,7,3,11,8,2])
    f=np.array([1,1,1,3,1,3])
    t=np.array([30,30,30,30,28,30])
    np.testing.assert_array_equal(ids[rotate(f,t,ids)],[7,3,9,2,8,11])


def test_scalar_and_unequal_recording_counts():
    field=np.array([0,0,0,1])
    y=np.array([1,1,0,1])
    coef,delta=fit(np.ones((4,1)),np.zeros(4),field,y,8.)
    assert abs(4*expit(coef[0])+16*coef[0]-10/3)<1.e-10
    assert delta<1.e-9


def test_isolation_and_permutations():
    z,x,f,idx,y=example()
    p,stats=forecasts(z,x,f,idx,y)
    assert p.shape==(54,11) and METHODS[-1]=='synchrony_joint'
    assert stats['maximum_gap']<1.e-7
    perm=np.r_[np.arange(54)[::-1],np.arange(54,108)[::-1]]
    q,_=forecasts(z[perm],x[perm],f[perm],idx[perm],y[::-1])
    np.testing.assert_allclose(q,p[::-1],atol=1.e-11,rtol=0.)
    z[-3:]=.25
    x[-3:,5:8]=0
    q,_=forecasts(z,x,f,idx,y)
    np.testing.assert_allclose(q[:-3],p[:-3],atol=1.e-13,rtol=0.)


def test_refuse_future_labels_and_invalid_times():
    z,x,f,idx,y=example()
    with pytest.raises(ValueError):forecasts(z,x,f,idx,np.r_[y,1])
    x[-2,0]=48
    with pytest.raises(ValueError):forecasts(z,x,f,idx,y)
