import numpy as np
from repeat_rna_eight_hour import log_linear, features, fit_rows


def test_three_clock_log_slope_extrapolates_to_twice_the_last_observed_time():
    n = np.array([100001, 100001, 100001])
    frac = .8 * np.exp(-.4*np.arange(3))
    c = np.stack([np.floor(n*frac),n], axis=-1)[None]
    for weighted in (False,True):
        np.testing.assert_allclose(log_linear(c,weighted),.8*np.exp(-1.6),atol=2e-5)


def test_allowed_input_sets_keep_kinetic_correction_out_of_the_baseline():
    c = np.array([[[5,10],[4,10],[3,10]], [[4,21],[4,20],[3,19]]])
    field = {'delayed/cap160/width0.75/median':np.array([.13,.14]),
             'instant/cap160/width0.75/median':np.array([.1,.2]),
             'early/persistence':np.array([3.5/11,3.5/20])}
    xs, anchors = features(c,np.array([.1,.2]),np.array([1,2]),2.,field)
    assert xs['full'].shape==(2,13) and xs['early_only'].shape==(2,10) and xs['instantaneous'].shape==(2,11)
    np.testing.assert_allclose(xs['early_only'][:,8], [.2,.4])
    np.testing.assert_array_equal(anchors['full'],field['delayed/cap160/width0.75/median'])
    np.testing.assert_array_equal(anchors['early_only'],field['early/persistence'])
    train={'genes':np.array(['a','b','c']),'folds':np.array([0,1,1])}
    query={'genes':np.array(['a','d','c']),'folds':np.array([0,1,1])}
    f,q=fit_rows(train,query,0)
    assert f.tolist()==[False,True,True] and q.tolist()==[True,False,False]
