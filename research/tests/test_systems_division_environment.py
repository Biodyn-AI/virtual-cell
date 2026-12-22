import numpy as np
from scripts import systems_division_environment as env


def test_context_substitution_uses_only_completed_pilots_and_equal_frame_weights():
    features = np.array([[0.,2.],[2.,4.],[5.,7.],[70.,90.]])
    fields = np.array([3,3,7,3])
    hours = np.array([2,2,2,24])
    keep = hours+2<=24
    center = env.reference(features[keep],fields[keep],hours[keep])
    np.testing.assert_allclose(center,[3.,5.])


def test_offset_contrast_is_zero_for_identical_contexts():
    a = np.array([[.4,.15,.45],[.8,.15,.05]])
    np.testing.assert_array_equal(env.effect(a,a),np.zeros((2,2)))


def test_mixed_reference_stays_between_extremes():
    lo,hi = np.array([.2,.7]),np.array([.9,.4])
    np.testing.assert_allclose(env.start(lo,hi,256),[.55,.55])
    np.testing.assert_array_equal(env.start(lo,hi,0),lo)
