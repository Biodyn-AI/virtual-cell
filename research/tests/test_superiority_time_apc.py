import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_weights_follow_leave_one_out_error_and_are_scale_invariant():
    from superiority_time_apc import calibration_weights
    y=np.array([[2.,9.],[4.,-3.],[6.,6.],[7.,5.]])
    pool=np.stack((y, y+1, y+4))
    weights=calibration_weights(pool,y)
    assert np.all(weights[0]>weights[1]) and np.all(weights[1]>weights[2])
    np.testing.assert_allclose(weights.sum(axis=0),1.)
    np.testing.assert_allclose(weights,calibration_weights(pool*np.array([3.,2.]),y*np.array([3.,2.])))


def test_p21_coupling_preserves_the_mean_for_intact_cells():
    from superiority_time_coupling import models
    y=np.array([[-.2,0.,-.18],[-.1,-.05,-.13]])
    p=models(y)['p21_coupling']
    np.testing.assert_allclose(p[:,[0,2]].mean(axis=1),y[:,[0,2]].mean(axis=1))


def test_scale_conversion_and_causal_phase_features():
    from superiority_time_rpe import units
    from superiority_time_rpe_source import features
    readings=np.array([[4.,5.,8.],[1.,2.,3.],[4.,5.,6.]])
    m,s=units(readings)
    m2,s2=units(3*readings+10)
    np.testing.assert_allclose((readings-m)/s,((3*readings+10)-m2)/s2)
    t=np.arange(-60,701,10);values=t.copy()
    expected=features(t,values)[:3]
    values[t>240]+=1000
    np.testing.assert_array_equal(features(t,values)[:3],expected)


def test_phase_duplicate_signatures_detect_rescaling_but_ignore_future():
    from superiority_time_phase_source import signatures
    t=np.arange(-60,701,10);values=np.cos(t/60)+t/100
    a,b=signatures(t,values)
    values[t>240]+=300
    assert signatures(t,values)==(a,b)
    scaled_a,scaled_b=signatures(t,3*values+50)
    assert scaled_a!=a and scaled_b==b
