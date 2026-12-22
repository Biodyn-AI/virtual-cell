import numpy as np
import pytest
from scripts import systems_citrate_tangent_test as score


def test_replay_requires_matching_methods_and_eliminates_no_rows():
    d = np.array([4,4,8])
    e = np.zeros((3,2,6))
    e[0,1,:2] = [.4,-.4]
    e[1,1,:2] = [.2,-.2]
    e[2,0,:2] = [.1,-.1]
    names = ['b','mix25(a | b)','mix50(a | b)','mix75(a | b)']
    a = [.3,.225,.15,.075]
    b = [0.,.025,.05,.075]
    expected = np.array([a,b])
    names = names[1:]+names[:1]
    expected = expected[:,[1,2,3,0]]
    points = list(zip(names,expected.mean(0),strict=True))
    loss = score.replay(d,e,['a'],['b'],points)
    np.testing.assert_allclose(loss,expected,rtol=0.,atol=1.e-14)
    for wrong in [points[:-1],points[::-1],points+points,[(names[0],.99),*points[1:]]]:
        with pytest.raises(ValueError):
            score.replay(d,e,['a'],['b'],wrong)


def test_forecast_folder_matches_receipt():
    assert score.FORECASTS=='2026-12-19-systems-citrate-tangent'
