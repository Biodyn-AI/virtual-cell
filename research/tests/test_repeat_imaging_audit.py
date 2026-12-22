"""Resampling two repeated measurements must reconstruct the target in each draw."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_imaging_audit import physical_scores


def test_repeated_chemicals_change_reference_in_draw():
    # The first chemical has observations on both plates; the other two occur once.
    raw = np.array([[[0.0], [2.0], [np.nan]], [[4.0], [np.nan], [3.0]]])
    pred = np.array([[[0.0], [3.0]], [[4.0], [2.0]], [[3.0], [6.0]]])
    freq = np.array([[2, 0], [1, 1], [0, 2]])
    got = physical_scores(raw, pred, np.array(["a", "b"]), freq)
    expected = []
    for mult in freq:
        total = np.zeros(2)
        den = 0.0
        for j in range(3):
            used = np.isfinite(raw[:, j, 0])
            sub = mult[used]
            if not np.any(sub):
                continue
            y = np.average(raw[used, j, 0], weights=sub)
            w = np.mean(sub)
            total += w * abs(pred[j, :, 0] - y)
            den += w
        expected.append(total / den)
    np.testing.assert_allclose(got, expected)
