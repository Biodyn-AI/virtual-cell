import numpy as np
import pytest
from scripts import systems_citrate_reference_test as score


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
    loss = score.prior_test.prior_test.replay(d,e,['a'],['b'],points)
    np.testing.assert_allclose(loss,expected,rtol=0.,atol=1.e-14)
    for wrong in [points[:-1],points[::-1],points+points,[(names[0],.99),*points[1:]]]:
        with pytest.raises(ValueError):
            score.prior_test.prior_test.replay(d,e,['a'],['b'],wrong)


def test_forecast_folder_matches_receipt():
    assert score.FORECASTS=='2026-12-19-systems-citrate-reference'

    assert score.REFERENCES==['redistribute/diagonal','aux886/ridge','pools901']
    assert len(set(score.CODE))==len(score.CODE)
    assert score.model.NAMES[:4]==['reference911/'+k for k in ('redraw4','redraw2','both','reverse')]


def test_transfer_controls_keep_all_new_mixtures_without_own():
    names = score.model.NAMES
    terms,_,groups = score.extend(np.arange(2),['old'],names,np.zeros((2,9,6)))
    controls = [terms[i] for i in groups['controls']]
    assert len(set(controls))==70
    assert len(groups['own'])==24
    assert all('old' not in x and x!='reference911' for x in controls)
    assert all(k in controls for k in names[:-1])
