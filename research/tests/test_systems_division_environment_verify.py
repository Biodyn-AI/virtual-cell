import numpy as np
from scripts import systems_division_environment_verify as check


def test_frame_means_take_equal_weight():
    features = np.array([[0.,2.],[2.,4.],[5.,7.],[70.,90.]])
    frame_ids = [np.array([2]),np.array([1,0])]
    np.testing.assert_allclose(check.average(features,frame_ids),[3.,5.])
