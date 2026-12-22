import numpy as np
from scripts import growth1101_score as test


def test_reselection_retains_conditional_and_all_six_input_models():
    old = np.full((2,57),7.)
    old[0,45] = 4.
    extra = np.full((2,5),6.)
    extra[:,4] = [3.,5.]
    old[:,56] = extra[:,0]
    best_full = np.array([4.,1.])
    prior = test.earlier(old,extra,best_full)
    np.testing.assert_array_equal(prior,[[3.,3.,3.],[5.,5.,1.]])
    new = np.full((2,20),9.)
    new[:,10] = [5.,2.]
    new[:,-1] = .2
    np.testing.assert_array_equal(test.fields(new,prior),[[3.,3.,3.,3.,3.,5.],[5.,5.,2.,2.,1.,2.]])


def test_control_mixtures_exclude_nominee_and_interstudy_blends():
    x = np.arange(60).reshape(10,6)
    labels,forecasts = test.bank(x,np.ones((10,4)))
    assert len(labels)==20==len(set(labels))
    np.testing.assert_array_equal(forecasts[:,5],x[:,:2].mean(1))
    np.testing.assert_array_equal(forecasts[:,14],x[:,3:5].mean(1))
    np.testing.assert_array_equal(forecasts[:,-1],x[:,5])
