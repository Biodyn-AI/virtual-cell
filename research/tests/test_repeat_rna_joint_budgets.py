import numpy as np

from repeat_rna_joint_budgets import shared_budget_gains


def test_counts_keep_both_sites_paired_and_reselect_the_strongest_rival():
    # Columns contain the nominee, rival A and rival B. Different rivals win in each block.
    block = np.array([[[1., .5, 2.], [1., 2., .5]],
                      [[1., 2., .5], [1., .5, 2.]]])
    losses = np.stack((block, block[:, ::-1] * 2), axis=1)
    weights = np.array([[1, 1], [2, 0], [0, 2]])
    gains = shared_budget_gains(losses, weights)
    assert gains.shape == (3, 2, 2)
    np.testing.assert_allclose(gains[0], .2)
    np.testing.assert_allclose(gains[1:], -1.)
