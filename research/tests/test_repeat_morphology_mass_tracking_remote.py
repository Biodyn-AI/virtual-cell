import numpy as np
from repeat_morphology_mass_tracking_remote import stream_fields


def test_streamed_geometry_retains_boundary_and_reads_mass_from_linked_row():
    raw = np.zeros((12, 10))
    for frame, hour in enumerate((0, 2, 4, 6, 8), 1):
        labels = (7, 9) if hour < 4 else (9, 7)
        for side, label in enumerate(labels):
            i = 2 * (frame - 1) + side
            raw[[0, 2, 3, 4, 7, 8], i] = 20 * side, 80 + side, hour, label, 1, frame
    cells = [
        {
            "field": "A1/position_1",
            "track_id": "track",
            "native_id": "7",
            "origin_hours": "0",
            "time4": "2",
        }
    ]
    assert stream_fields((raw[:, :3], raw[:, 3:7], raw[:, 7:]), cells) == {
        "track": (80.0, 0)
    }
