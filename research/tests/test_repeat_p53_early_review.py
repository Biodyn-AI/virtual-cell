import numpy as np
from repeat_p53_early_review import strongest_interval


def test_conditional_bounds_reselect_best_alternative_across_dose_resamples():
    # The first model wins in every group even when the strongest alternative switches.
    groups=np.array([[0,1,2],[0,2,1],[0,1,2]],float)
    lo,hi=strongest_interval(groups,0)
    assert 1 <= lo <= hi < 2
