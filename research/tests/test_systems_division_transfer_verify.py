import numpy as np
from scripts import systems_division_transfer as m
from scripts import systems_division_transfer_verify as check


def test_direct_refits_and_visible_histories_reproduce_all_predictions():
    rng = np.random.default_rng(42)
    f = rng.integers(0,8,90)
    t = rng.integers(0,4,len(f))*6+24
    t[f==0] = 24
    x = rng.normal(size=(90,7))
    y = rng.normal(size=90)
    units = np.arange(9)
    state,active = check.centered(x,y,f,t,units)
    issued,valid = m.states(x,y,f,t,units)
    np.testing.assert_equal(active,valid)
    np.testing.assert_allclose(state,issued,atol=1.e-12)
    complete = check.regress(state,active,False)
    local = check.regress(state,active,True)
    np.testing.assert_allclose(complete,m.transitions(state,active,True),atol=1.e-12)
    np.testing.assert_allclose(local,m.transitions(state,active),atol=1.e-12)
    for key in ('joint','diagonal','recent','first','persistence'):
        pred = check.history(state,active,local,key)
        np.testing.assert_allclose(m.project(state,active,local,key),pred,atol=1.e-12)
        np.testing.assert_equal(pred[-1],0.)
