import numpy as np
import pytest

from scripts.repeat_marker_gap import decompose


def test_removing_marker_keeps_rival_fixed():
    # A and B have opposite rankings on the two proteins, and A wins overall.
    table = np.tile([[1.,6.,2.],[3.,1.,1.]],(3,1,1))
    key = decompose(table,['a','b','consensus'],['one','two'])
    assert key['winner']=='a'
    assert key['gain']==pytest.approx(.5)
    assert key['markers']['one']['gain']==-1
    assert key['markers']['one']['other_markers_gain']==2
    assert key['markers']['two']['other_markers_gain']==-1
    assert key['markers']['two']['interval95']==[2.,2.]
