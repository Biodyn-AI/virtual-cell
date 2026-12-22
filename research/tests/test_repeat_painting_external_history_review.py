import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_external_history_review import repeat_reference


def test_another_measured_plate_and_complete_features():
    # The second chemical has only one complete physical plate and cannot enter repeat comparisons.
    raw = np.array(
        [
            [[1.0, 5.0], [0, 2]],
            [[3.0, 7.0], [np.nan, 2]],
            [[5.0, 9.0], [np.nan, np.nan]],
        ]
    )
    values = np.array([[[3.0, 7.0]], [[0.0, 2.0]]])
    stats = repeat_reference(raw, values, ["a", "b"])
    assert stats["compounds"] == 1
    assert stats["physical_comparisons"] == 3
    # Leave each plate out in turn; compare to the remaining-plate mean.
    assert stats["other_plate_mae"] == 2
    assert np.isclose(stats["method_mae"][0], 4 / 3)
    assert stats["range_of_plates"] == [3, 3]
