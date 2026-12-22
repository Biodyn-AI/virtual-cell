"""Small non-biological recording loss arrays for the overlap check."""
import numpy as np
from scripts import systems_division_neighborhood_overlap as x


def test_only_common_improvements_clear_tolerance():
    own=np.array([[.4,.4-1.e-15,.4-.012,.41],[.36,.41,.42,.49]])
    other=own[:,[0,3,2,1]]
    assert x.better(own,0).tolist()==[False,False,False,False]
    own[1,2]=.35
    assert x.better(own,0).tolist()==[False,False,True,False]
    assert not (x.better(own,0)&x.better(other,0)).any()


def test_zero_resampled_loss_masks_only_percentages():
    old=np.array([.0,.2,.1])
    proposed=np.array([.1,.1,.09])
    item=x.fixed(old,proposed)
    assert item['relative'] is None and item['undefined']==1
    assert abs(item['gain']-np.mean(old-proposed))<1.e-14
    np.testing.assert_allclose(item['omissions'],[.055,-.045,0],atol=1.e-13)
