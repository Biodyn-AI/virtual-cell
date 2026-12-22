"""Resampling a repeated physical endpoint gives genuinely identical methods identical scores."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_d_audit import clustered


def test_joint_resampling_keeps_methods_paired_and_recomputes_measured_target():
    raw = np.array([[[0.0], [1.0], [2.0], [3.0]], [[4.0], [5.0], [6.0], [7.0]]])
    reference = raw.mean(0)
    pred = np.stack([reference, reference, reference + 8], axis=1)
    scores = clustered(raw, pred, raw, ["a", "a", "b", "b"], 100)
    np.testing.assert_array_equal(scores[:, 0], scores[:, 1])
    assert scores[:, 0].max() == 2 and scores[:, 0].min() == 0
    assert (scores[:, 2] > scores[:, 0]).all()
