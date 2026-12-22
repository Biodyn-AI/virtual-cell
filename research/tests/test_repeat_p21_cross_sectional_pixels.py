import numpy as np
from repeat_p21_cross_sectional_pixels import resolve


def test_p53_channel_uses_only_calibration_indices_and_both_prespecified_thresholds():
    a=np.arange(20.);b=-a
    choices,accepted=resolve(a,b,{'green':a,'far_red':b})
    assert accepted=='far_red' and choices['far_red']['p53_correlation']==1.
    almost={'green':a,'far_red':a};assert resolve(a,b,almost)[1] is None
