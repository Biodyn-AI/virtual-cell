import numpy as np
from scripts import division1040 as m


def test_transient_disturbance_and_persistent_ramp():
    x = np.zeros((3,4,2))
    x[0,:3,0] = 3.
    x[1,0,0],x[1,1,0] = -4.,4.
    z = m.moments(x,'joint')
    assert z[0,0] > .8 and z[1,6] > .8
    assert np.all(z[:,0]+z[:,6] < 1.)
    assert np.all(z[:,0]+z[:,6] > 0.)
    assert np.all(m.moments(x,'no_ramp')[:,:6]==0)
    assert np.all(m.moments(x,'no_spike')[:,6:]==0)


def test_absent_channel_and_noise():
    rng = np.random.default_rng(1040)
    x = rng.normal(size=(27,4,2))
    for mode,index in [('area',1),('shape',0)]:
        other = x.copy()
        other[:,:,index] += 12.
        np.testing.assert_array_equal(m.moments(x,mode),m.moments(other,mode))
    assert np.max(abs(m.moments(x,'joint')-m.moments(x,'white')))>1.e-3


def test_pilot_only_scales_and_rotation():
    x = np.zeros((5,4,2))
    x[:3,:,0]=4.
    x[3:,:,1]=.9
    np.testing.assert_array_equal(m.scales(x[:3]),[1.5,.125])
    first = np.arange(5)*.05
    ids = dict(field=np.array([1,1,2,2,1]),hour=np.array([1,2,1,1,1]))
    np.testing.assert_allclose(m.rotate(first,ids), first[[4,1,3,2,0]])
