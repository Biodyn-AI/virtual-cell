"""No outcomes are required for these checks of the local division rate."""
import numpy as np
import pytest
from scripts.repeat_live_forward_rate import METHODS, images, forecasts


def example():
    field = np.repeat([3,5], 60)
    x = np.zeros((len(field),30))
    x[:,0] = np.tile(np.repeat(np.arange(24,48,2),5),2)
    x[:,1] = np.tile([2.,2.,4.,6.,5.],24)
    x[:,2] = np.tile([1,1,1,1,0],24)
    x[:,5] = np.tile([1,1,0,0,0],24)
    x[:,9] = np.log(10.)
    x[:,10] = .05
    rng = np.random.default_rng(42)
    scores = rng.random((len(x),3))
    scores[:,0] = .02
    return x,field,scores


def test_sister_boundaries_and_equal_rate_allocation():
    x,f,s = example()
    frame = images(x,f)
    assert np.all(frame['older']==2.)  # One pair aged two and one survivor aged four.
    assert np.all(frame['daughters']==3)
    q = forecasts(x,f,s)
    assert q.shape==(60,14) and METHODS[-1]=='forward_joint'
    np.testing.assert_array_equal(q[:,0],s[x[:,0]>=36,1])
    np.testing.assert_allclose(q[:,-1],q[:,0],atol=2.e-15)
    np.testing.assert_allclose(q[:,METHODS.index('forward_fresh_rate')],2./60.)


def test_lag_and_single_survivor():
    x,f,s = example()
    x[x[:,0]==36,10] = .1
    q = forecasts(x,f,s)
    now = x[x[:,0]>=36,0]==36
    assert np.all(q[now,-1]>q[now,0])
    np.testing.assert_allclose(q[now,1],q[now,0],atol=1.e-14)
    assert np.all(q[now,METHODS.index('forward_half_count')]>q[now,-1])
    qint = q[now,METHODS.index('forward_intensity')]
    assert np.all((qint>q[now,0])&(qint<q[now,-1]))


def test_zero_difference_clipping_and_preserving_boundaries():
    x,f,s = example()
    x[x[:,0]==36,10] = .01
    s[x[:,0]==36,1] = np.arange(10)%2
    q = forecasts(x,f,s)
    current = x[x[:,0]>=36,0]==36
    np.testing.assert_allclose(q[current,METHODS.index('forward_fresh_rate')],1./60.)
    np.testing.assert_array_equal(q[current,0],q[current,-1])


def test_truncated_future_and_image_order():
    x,f,s=example()
    x[:,10] *= 1.+(x[:,0]-30.)/32
    q = forecasts(x,f,s)
    for t in range(36,48,2):
        subset = x[:,0]<=t
        np.testing.assert_allclose(forecasts(x[subset],f[subset],s[subset]),q[x[x[:,0]>=36,0]<=t])
    ids=np.random.default_rng(13).permutation(len(f))
    np.testing.assert_allclose(forecasts(x[ids],f[ids],s[ids]),
                               q[np.searchsorted(np.where(x[:,0]>=36)[0],ids[x[ids,0]>=36])])


def test_no_cross_recording_or_training_side_effect():
    x,f,s = example()
    q = forecasts(x,f,s)
    x[f==3,10] = .3
    s[x[:,0]<36] = .9
    changed = forecasts(x,f,s)
    np.testing.assert_array_equal(changed[f[x[:,0]>=36]==5],q[f[x[:,0]>=36]==5])


def test_refuse_missing_or_ambiguous_frames():
    x,f,s = example()
    subset = x[:,0]!=32
    with pytest.raises(ValueError):
        forecasts(x[subset],f[subset],s[subset])
    for column,value in [(0,48),(9,2.),(10,.33),(1,1.),(2,2.),(5,.1)]:
        other=x.copy()
        other[0,column]=value
        with pytest.raises(ValueError):
            forecasts(other,f,s)
    s[-1,1]=np.nan
    with pytest.raises(ValueError):
        forecasts(x,f,s)


def test_constant_exposure_and_variable_counts():
    x,f,s = example()
    x[x[:,0]==32,9] = np.log(20)
    q = forecasts(x,f,s)
    current = x[x[:,0]>=36,0]==36
    np.testing.assert_allclose(q[current,METHODS.index('forward_fresh_rate')],3./60.)
    np.testing.assert_allclose(q[current,METHODS.index('forward_constant_count')],q[current,0])
    assert np.all(q[current,-1]>q[current,0])
