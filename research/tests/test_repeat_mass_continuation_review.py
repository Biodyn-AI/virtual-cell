import numpy as np
from repeat_mass_continuation_review import endpoint


def test_original_clock_and_segment_identity_are_scored_independently():
    fr = np.repeat(np.arange(1, 122), 2)
    ids = np.tile([1, 2], 121)
    ids[(fr > 81) & (ids == 1)] = 3
    x = np.tile([10.0, 70.0], 121)
    rows = np.c_[fr, fr / 10, ids, x, np.zeros(len(fr)), np.ones(len(fr)) * 330]
    cell = {
        "site": "York",
        "track_id": "x",
        "native_id": "1",
        "origin_frame": "1",
        "origin_hours": ".1",
        "decision_frame": "81",
    }
    assert endpoint(rows, [cell])["x"] == (0, 1, 1, 0, None)


def test_camera_end_leaves_both_targets_unmeasured():
    fr = np.arange(1, 105)
    rows = np.c_[fr, fr / 10, np.ones(len(fr)), fr * 0.1, fr * 0.2, np.ones(len(fr))]
    cell = {
        "site": "York",
        "track_id": "x",
        "native_id": "1",
        "origin_frame": "1",
        "origin_hours": ".1",
        "decision_frame": "81",
    }
    assert endpoint(rows, [cell])["x"] == (0, 0, 0, 1, None)
