import numpy as np
from scripts import systems_division_transfer as m


def test_transitions_leave_one_movie_out_and_respect_absent_windows():
    rng = np.random.default_rng(42)
    values = rng.normal(size=(8,4,3))
    valid = np.ones((8,4),bool)
    valid[2,1] = False
    actual = m.transitions(values,valid)
    altered = values.copy()
    altered[4] += 1000.
    altered[2,1] = np.nan
    np.testing.assert_allclose(m.transitions(altered,valid)[4],actual[4],atol=1.e-9)
    for lag in (1,2,3):
        use = valid[:,:-lag]&valid[:,lag:]
        use[4] = False
        x,y = values[:,:-lag][use],values[:,lag:][use]
        beta = np.linalg.solve(x.T@x+np.eye(3),x.T@y)
        np.testing.assert_allclose(actual[4,lag-1],beta,atol=1.e-11)


def test_lag_specific_extrapolation_and_no_after_48_updates():
    state = np.array([[[0.],[0.],[0.],[3.]]])
    valid = np.array([[False,False,False,True]])
    trans = np.arange(1.,4.).reshape(1,3,1,1)
    pred = m.project(state,valid,trans,'joint')
    np.testing.assert_allclose(pred.ravel(),[3.,6.,9.,4.5])
    np.testing.assert_equal(m.project(state,~valid,trans,'joint'),0.)
    np.testing.assert_allclose(m.project(state,valid,trans,'persistence').ravel(),[3.,3.,3.,1.5])


def test_center_has_no_effect_on_empty_blocks_and_identical_movies():
    x = np.arange(18,dtype=float).reshape(6,3)
    f = np.array([10,10,10,20,20,20])
    h = np.array([24,26,32,24,26,32])
    x[3:] = x[:3]
    centered,active = m.states(x,np.ones(6),f,h,np.array([10,20,30]))
    np.testing.assert_allclose(centered,0.,atol=1.e-13)
    np.testing.assert_equal(active[:,0],[True,True,False])
    assert not active[:,2:].any()
