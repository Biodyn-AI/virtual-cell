import numpy as np
import pytest
from scripts import growth1078_source as source


def test_reversed_wells_collapse_and_repeated_values_do_not_multiply_rows():
    records = {}
    seen = source.put(records,1,'X','b',3.,'a',2.,[.1,None,.3],.5)
    assert seen is False
    assert source.put(records,1,'X','a',2.,'b',3.,[.1,.3],.5)
    assert records=={(1,'X','a','b'):{(2.,3.):(.2,.5)}}
    with pytest.raises(ValueError):
        source.put(records,1,'X','a',2.,'b',3.,[.3],.5)


def test_log_dose_match_no_unbounded_extrapolation():
    ref = {1.:(.9,.8),4.:(.5,.4),16.:(.3,.1)}
    x = source.interpolate(ref,[.98,2.,4.,8.,16.])
    np.testing.assert_allclose(x,[[.9,.8],[.7,.6],[.5,.4],[.4,.25],[.3,.1]])
    assert source.interpolate(ref,[.1,1.,2.]) is None
    assert source.interpolate(ref,[1.,2.,32.]) is None


def test_four_distinct_center_windows_and_response_channels():
    curves = {(1,'Y',drug):{dose:(dose/4.,dose/8.) for dose in range(1,5)} for drug in 'ab'}
    combo = {(i,j):(i*j/16.,i*j/32.) for i in range(1,5) for j in range(1,5)}
    packet = source.windows(curves,(1,'Y','a','b'),combo)
    assert packet.shape==(4,15,2)
    np.testing.assert_allclose(packet[:,10,0],[4/16,6/16,6/16,9/16])
    np.testing.assert_allclose(packet[:,:,0],2*packet[:,:,1])
    del combo[1,1]
    assert source.windows(curves,(1,'Y','a','b'),combo) is None
