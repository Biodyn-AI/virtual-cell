import numpy as np
import pytest
from scripts.systems_refractory_score import NAMES, check_endpoints, compare


def test_endpoint_replay_blind_to_nonendpoint_output():
    y = np.arange(48,dtype=float).reshape(6,4,2)
    a = dict(predictions=y,names=NAMES,minutes=[30,60],genes=list('ABCD'))
    b = dict(a,predictions=y[[1,0]],names=['pulse_recovery','pulse_response'])
    check_endpoints(a,b)
    y[3] = 0.
    check_endpoints(a,b)
    with pytest.raises(ValueError):
        check_endpoints(dict(a,minutes=[30,90]),b)
    y[0,0,0] += 1.e-10
    with pytest.raises(ValueError):
        check_endpoints(a,b)


def test_paired_contribution_denominator_and_percentiles():
    x = np.array([3.,5.,4.,4.,3.,5.,8.])
    rows = compare(np.tile(x,(103,1)),2)
    assert rows['rms_shape']['gain_pct']==pytest.approx(20.)
    assert rows['rms_amplitude']['gain_pct']==pytest.approx(20.)
    assert rows['peak_amplitude']['gain_pct']==pytest.approx(40.)
    assert rows['peak_shape']['gain_pct']==pytest.approx(0.)
    assert rows['RR_v_II']['lower_pct_97_5']==pytest.approx(40.)
    assert rows['RR_v_zero']['upper_pct_95']==pytest.approx(62.5)
    np.testing.assert_array_equal(rows['peak_shape_minus_amplitude']['omissions'],[-2.,-2.])
