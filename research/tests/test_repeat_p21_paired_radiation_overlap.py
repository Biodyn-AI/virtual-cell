import numpy as np
from repeat_p21_paired_radiation_overlap import match_background_offsets


def test_match_requires_one_uniform_offset_across_all_earlier_times():
    z=np.array([[101.,103.,108.],[90.,98.,106.],[50.,55.,60.],[0.,3.,5.]])
    known=np.array([[1.,3.,8.],[20.,25.,30.],[220.,225.,230.],[12.,19.,25.]])
    np.testing.assert_array_equal(match_background_offsets(z,known),[0,-1,-1,-1])
