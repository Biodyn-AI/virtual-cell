import numpy as np
from scripts import growth1078_verify as replay


def test_new_reselection_and_paired_contrasts_with_distinct_nominees():
    rng = np.random.default_rng(108)
    losses = rng.uniform(1,2,(12,97))
    losses[0,91] = .25
    old = np.full((12,2),1.5)
    targets,pairs,gain = replay.contrasts(losses,old)
    np.testing.assert_array_equal(targets[0,:4],np.full(4,.25))
    np.testing.assert_array_equal(targets[:,4],losses[:,:91].min(1))
    np.testing.assert_allclose(gain[:,:5],targets-losses[:,[-1]])
    np.testing.assert_allclose(gain[:,-2],losses[:,9]-losses[:,8])
    np.testing.assert_allclose(gain[:,-1],losses[:,11]-losses[:,10])
    np.testing.assert_allclose(gain[:,5:],pairs)


def test_literal_absolute_loss_is_applied_after_pair_composition():
    x = np.zeros((2,14))
    x[:,1] = 4.
    labels,errors = replay.losses(x,np.full((2,5),.5),np.array([2.,1.]))
    assert len(labels)==91
    assert errors.shape==(2,97)
    np.testing.assert_array_equal(errors[:,13],[0.,1.])
