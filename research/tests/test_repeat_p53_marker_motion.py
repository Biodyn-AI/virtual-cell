import numpy as np
from scipy import ndimage
from repeat_p53_marker_motion import link_one


def test_reciprocal_template_recovers_motion_and_rejects_empty_marker():
    rng=np.random.default_rng(42)
    previous=ndimage.gaussian_filter(rng.normal(size=(90,100)),1)
    current=np.roll(previous,(3,-2),axis=(0,1))
    assert np.array_equal(link_one(previous,current,np.array([40,40])),[43,38])
    assert link_one(previous,np.zeros_like(current),np.array([40,40])) is None
