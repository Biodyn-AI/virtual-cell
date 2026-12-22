import numpy as np
from repeat_p53_ncs_mechanism import map_profiles


def test_response_scale_uses_same_nineteen_observations():
    curve=np.stack([np.arange(20.)**2,np.arange(20.)[::-1]**2])
    early=np.stack([4+3*curve[0,:19],np.zeros(19)])
    outputs=map_profiles(early,["rising","falling"],curve)
    assert np.isclose(outputs["ncs_affine_rising"][0],4+3*curve[0,19])
    assert np.isclose(outputs["ncs_closest_prior"][0],4+3*curve[0,19])
    assert np.isclose(outputs["ncs_affine_falling"][1],0)
