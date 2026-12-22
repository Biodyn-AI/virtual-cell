import numpy as np
import pytest

from scripts.repeat_five_joint_bound import common, regimes, interval, quarter_loss


def test_omissions_have_equal_participant_weights_and_reselect_best():
    curves=np.array([[.4,.8,.65],[.9,.45,.8],[.9,.45,.7]])
    grams=np.repeat(np.eye(2)[None],3,axis=0)
    grams[:,0,0]=curves[:,0]
    matrices,best=regimes(grams,curves)
    assert np.allclose(best,[1.70/3,.45,.625,.625])
    assert np.allclose(matrices[:,0,0],[2.2/3,.9,.65,.65])


def test_late_constraint_changes_optimum():
    grams=np.array([[[1.,0.],[0.,4.]],[[4.,0.],[0.,1.]]])
    weights,dual,lower,upper=common(grams,np.ones(2),[0])
    assert np.allclose(weights,.5,atol=1.e-6)
    assert np.allclose(dual,.5,atol=1.e-6)
    assert lower<=-25.+1.e-8 and upper>=-25.-1.e-8 and upper-lower<.00001


def test_quarter_distance_replay():
    scores=np.array([[0.,4.],[1.,0.]])
    q=np.array([[2.25],[.0625]])
    assert np.allclose(quarter_loss(scores,q,np.array([.7,.3])),[.36,.49])


def test_intervals_use_selected_hurdle_in_each_draw():
    draws=np.array([[1.,0.],[0.,1.],[.5,.5]])
    lo,hi=interval(draws,np.array([1.,2.,2.]),np.array([.5,2.]))
    assert np.allclose([lo,hi],[.9375,49.6875])


def test_rejects_bad_constraints():
    with pytest.raises(ValueError):
        common(np.eye(2)[None],np.array([0.]),[0])
