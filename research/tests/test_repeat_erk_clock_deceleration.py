import numpy as np
from repeat_erk_clock_deceleration import derived, CORRECTED


def test_saturating_continuation_requires_measured_deceleration():
    x=np.zeros((4,11))
    x[:,1:4]=[[0,2,3],[0,-1,-3],[0,2,1],[0,0,1]]
    names=["standardized/calibrated_field_adaptation","standardized/calibrated_no_temporal_adaptation",
           "standardized/field_adaptation","standardized/no_temporal_adaptation"]
    bank=np.tile([2.,1.,4.,3.],(4,1))
    add,accept=derived(x,names,bank)
    assert accept.tolist()==[True,False,False,False]
    assert add[CORRECTED].tolist()==[2,1,1,1]
    assert add["control/reversed_deceleration"].tolist()==[1,2,2,2]
    assert add["control/consistent_direction"].tolist()==[2,2,1,1]
