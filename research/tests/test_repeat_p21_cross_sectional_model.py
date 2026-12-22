import numpy as np
from repeat_p21_cross_sectional_model import rank_prior


def test_duplicate_trajectories_keep_tied_prior_predictions_tied():
    inputs=np.tile([0.,1.,.4,.7,.5,.5,.5],(3,1));template=np.ones((40,6));out=rank_prior(inputs,template,np.arange(40.)/40)
    assert np.isfinite(out).all() and np.ptp(out)==0
