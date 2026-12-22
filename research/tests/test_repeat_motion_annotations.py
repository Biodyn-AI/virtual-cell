import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_motion_annotations import match_markers


def test_strict_overlap_and_no_merged_identities():
    markers = np.array(
        [[1, 1, 1, 0, 2, 2, 0], [0, 0, 0, 0, 0, 0, 0], [3, 3, 0, 4, 4, 0, 0]]
    )
    outlines = np.array(
        [[8, 8, 0, 0, 9, 0, 0], [8, 8, 0, 0, 0, 0, 0], [6, 6, 6, 6, 6, 0, 0]]
    )
    points = match_markers(markers, outlines, 2)
    assert set(points) == {1}
    np.testing.assert_array_equal(points[1], [1.0, 1.0])
