import numpy as np

from repeat_rna_external_ridge_audit import compare


def test_reselects_the_strongest_rival_within_each_chromosome_draw():
    # The candidate is between the rival chromosome profiles. Resampling can
    # favor either side, which matters even with identical mean rival errors.
    loss = np.array([[.4, .1, .9], [.4, .9, .1]])
    stats = compare(loss, ['candidate','a','b'], 0, np.array([4,8]), seed=23)
    assert stats['rank'] == 1
    np.testing.assert_allclose(stats['gain'], .1)
    np.testing.assert_allclose(stats['interval'], [-.3,.1])

