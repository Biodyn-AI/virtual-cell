import numpy as np
from repeat_morphology_mass_tracking import native_field


def test_position_only_link_can_disagree_with_native_id_without_mass():
    # Columns are original row, frame, measured clock, assigned ID, x and y.
    points = []
    for frame, hour in enumerate((0, 2, 4, 6, 8), 1):
        labels = (7, 9) if hour < 4 else (9, 7)
        for x, label in zip((0, 20), labels, strict=True):
            points.append([len(points), frame, hour, label, x, 0])
    cells = [
        {"native_id": "7", "track_id": "chosen", "origin_hours": "0", "time4": "2"}
    ]
    assert native_field(np.array(points, float), cells) == {"chosen": (8, 0)}
    interrupted = np.array([r for r in points if r[1] != 3], float)
    assert native_field(interrupted, cells) == {"chosen": (None, None)}
