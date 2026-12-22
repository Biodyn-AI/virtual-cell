import numpy as np
from repeat_morphology_mass_tracking_score import cohorts


def test_tracking_agreement_requires_two_measured_outcomes_and_matching_detections():
    original = np.array([5.0, 3.0, np.nan, 7.0])
    linked = np.array([5.0, 9.0, 2.0, np.nan])
    same = np.array([1.0, 0.0, np.nan, np.nan])
    masks = cohorts(original, linked, same)
    assert masks["position_only"].tolist() == [True, True, True, False]
    assert masks["same_detection"].tolist() == [True, False, False, False]
    assert masks["different_detection"].tolist() == [False, True, False, False]
