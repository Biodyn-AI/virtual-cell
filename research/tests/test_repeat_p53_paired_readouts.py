import numpy as np
from repeat_p53_paired_readouts import pixel_means


def test_native_pixel_uses_matlab_coordinates_and_skips_a_crossed_boundary():
    image=np.add.outer(np.arange(50)*10,np.arange(50))
    got=pixel_means(image,np.array([[21,25],[1,1]]))
    assert np.isclose(got[0],224)
    assert np.isnan(got[1])
