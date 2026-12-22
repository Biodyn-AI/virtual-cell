import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_nci_component_gains import contrast


def test_conditional_analysis_reselects_both_families_draw_by_draw():
    names = ["left1", "left2", "right1", "right2"]
    point = np.array([4., 5., 6., 8.])
    draws = np.array([[4., 2., 4., 5.], [6., 7., 8., 4.]])
    gain = contrast(names, point, draws, names[:2], names[2:])
    assert gain["gain"] == 2.
    np.testing.assert_allclose(gain["interval"], [-1.9, 1.9])
