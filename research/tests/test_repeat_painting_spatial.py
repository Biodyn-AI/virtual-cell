from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
from repeat_painting_spatial import spatial_corrections, tail_components


def test_spatial_calibration_preserves_sign_and_unseen_plate():
    xy = np.array([[-1.0, -1.0], [-1.0, 0.0], [1.0, -1.0], [1.0, 0.0]])
    residual = np.array([[-2.0, 2.0], [-2.0, 2.0], [2.0, -2.0], [2.0, -2.0]])
    fitted = spatial_corrections(
        xy, np.repeat("x", 4), residual, xy, np.array(["x", "x", "x", "new"])
    )
    for correction in fitted.values():
        np.testing.assert_array_equal(correction[-1], [0, 0])
        assert correction[0, 0] < 0 < correction[2, 0]


def test_forest_predicts_finite_ordered_signed_responses():
    n = 80
    x = np.arange(n)[:, None] / 10 - 4
    x = np.tile(x, (1, 24))
    y = np.c_[x[:, 0] ** 3, -x[:, 0]]
    out = tail_components(x, y, x[[4, 75]])
    for pred in out.values():
        assert pred.shape == (2, 2)
        assert np.isfinite(pred).all()
        assert pred[0, 0] < 0 < pred[1, 0]
        assert pred[0, 1] > 0 > pred[1, 1]
