import numpy as np
import pytest
from scripts.repeat_live_frame import METHODS, views, forecasts, local_weights


def example():
    rng=np.random.default_rng(479)
    t=np.repeat(np.arange(24,48,2),9)
    f=np.tile(np.repeat([0,1,2],3),12)
    z=rng.uniform(.01,.36,(len(t),4))
    z[:,:2]=np.repeat(z[::3,:2],3,axis=0)
    h=rng.integers(0,2,len(f))
    y=rng.integers(0,2,len(f)//2)
    return z,f,t,h,y


def test_probabilities_and_summary():
    z=np.array([[.2,.5,.1,.5],[.2,.5,.2,.4]])
    values,summary=views(z,np.array([0,1]))
    np.testing.assert_allclose(values[:,0],6/13)
    np.testing.assert_allclose(values[:,-1],12/19)
    np.testing.assert_allclose(summary[:4],[.5,np.log(3.),np.log(4.),.6])
    assert summary[5]==1.
    z[:,1]=.2
    values,_=views(z,np.array([0,1]))
    np.testing.assert_allclose(values[:,0],values[:,-1])


def test_identity_kernel_gives_same_weights_as_unweighted():
    x=np.array([[[0.,1.]],[[.1,.9]]])
    y=np.array([[1.],[0.]])
    mass=np.ones(2)
    gram=np.array([p.T@p for p in x])
    rhs=np.array([p.T@t for p,t in zip(x,y)])
    w,gap=local_weights(np.ones((3,2)),gram,rhs,mass,2,.25)
    # Row forecasts are w and .1+.8w for w the second weight.
    expected=.92/(1.+.64+.5)
    np.testing.assert_allclose(w[:,1],expected)
    assert gap<1.e-10


def test_predictions_never_use_another_query_image():
    z,f,t,h,y=example()
    p,info=forecasts(z,f,t,h,y)
    assert info['maximum_probability_error']<1.e-5
    assert p.shape==(54,len(METHODS)) and info['maximum_gap']<1.e-6
    z[-3:]=.25
    h[-3:]=1-h[-3:]
    q,_=forecasts(z,f,t,h,y)
    np.testing.assert_allclose(q[:-3],p[:-3],rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(q[-3:],.25)


def test_rows_need_not_be_sorted_within_blocks():
    z,f,t,h,y=example()
    p,_=forecasts(z,f,t,h,y)
    perm=np.r_[np.arange(54)[::-1],np.arange(54,108)[::-1]]
    q,_=forecasts(z[perm],f[perm],t[perm],h[perm],y[::-1])
    np.testing.assert_allclose(q,p[::-1],atol=1.e-12)


def test_earlier_labels_only():
    z,f,t,h,y=example()
    with pytest.raises(ValueError):
        forecasts(z,f,t,h,np.r_[y,0])
    z[0,2]=np.nan
    with pytest.raises(ValueError):
        forecasts(z,f,t,h,y)
