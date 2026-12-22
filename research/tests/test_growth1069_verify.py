import numpy as np
import pytest
from scripts.growth1069_verify import certify


def test_explicit_corners_and_rejections():
    x = np.arange(34.).reshape(2,17)
    w = np.array([[.25,.75]])
    signed = np.array([[127,-127]])
    mix = np.zeros((1,17))
    mix[0,[0,3,6]] = 1.
    floor,upper = certify(x,w,signed,mix)
    assert floor[0]==.25*(2+5+16)-.75*(19+22+33)
    assert upper[0]==.25*(0+3+6)+.75*(17+20+23)
    with pytest.raises(AssertionError):
        certify(x,w,signed+2,mix)
    with pytest.raises(AssertionError):
        certify(x,w,signed,.95*mix)
