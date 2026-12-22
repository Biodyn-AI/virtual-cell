import numpy as np

from repeat_turnover_rate_identity import best_weight


def test_absolute_loss_optimum_uses_signed_distance_and_is_bounded():
    base=np.array([.1,.9,.3]);source=np.array([.9,.1,.4]);target=base+.25*(source-base)
    np.testing.assert_allclose(best_weight(base,source,target),.25)
    np.testing.assert_allclose(best_weight(base,source,2*base-source),0.)
    np.testing.assert_allclose(best_weight(base,source,2*source-base),1.)
