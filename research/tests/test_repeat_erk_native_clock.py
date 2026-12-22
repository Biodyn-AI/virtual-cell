import numpy as np
from repeat_erk_native_clock import original_objects, paired_truth


def test_asof_enrollment_keeps_missing_ambiguous_source_tracks():
    issue = original_objects([("11", "2", 1.), ("12", "2", .5), ("13", "3", 2.), ("14", "", 4.)])
    end = original_objects([("17", "3", 1.), ("18", "2", 4.)])
    assert len(issue) == 4
    got, status = paired_truth(issue, end)
    assert np.isnan(got["11"]) and status["11"] == "ambiguous"
    assert got["13"] == 0. and status["13"] == "unique"
    assert status["14"] == "unobserved"
