import numpy as np
from repeat_p21_probability109 import empirical_errors
from repeat_p21_historical_driver_recovery import calibrated_scores,period_means


def test_reconstructed_scores_match_native_weighted_cross_fitting_and_masking():
    rng=np.random.default_rng(325)
    labs=np.repeat([0,1],[9,18]);fold=np.arange(len(labs))%3
    target=rng.normal(size=len(labs));target[5]=np.nan
    center=rng.normal(size=len(labs));levels=np.arange(1,10)/10
    q=empirical_errors(np.tile(center[:,None],(1,9)),target,labs,fold)
    expected=np.maximum(levels*(target[:,None]-q),(levels-1)*(target[:,None]-q)).mean(1)
    actual=calibrated_scores(center,target,labs,fold)
    np.testing.assert_allclose(actual,expected,atol=1e-12,equal_nan=True)


def test_integrated_period_averages_use_all_reported_pulses():
    np.testing.assert_allclose(period_means(),[2.347470,3.163146,3.356324],atol=1e-6)
