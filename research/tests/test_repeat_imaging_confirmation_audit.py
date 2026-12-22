"""Crossed resampling must give one chemical's total weight to its actual observed plates."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_imaging_confirmation_audit import crossed_losses, aligned_bank, method_bank


def test_half_blend_and_additional_bank_use_the_same_scored_chemical():
    def archive(ids, label, values):
        return {
            "ids6": np.array(ids),
            "anchors6": np.array(["cal"]),
            "labels6": np.array([label]),
            "values6": np.array(values)[:, None, None],
        }

    original = archive(["a", "b"], "coupled_shape", [2.0, 5.0])
    alignment = archive(["b", "a"], "alignment_stack", [11.0, 17.0])
    covariance = archive(["a", "b"], "covariance_model", [7.0, 13.0])
    scored = np.array([False, True])
    names, values = method_bank(original, alignment, covariance, "6", scored)
    assert names[-1] == "fixed_half_project_alignment"
    np.testing.assert_array_equal(values[0, :, 0], [5.0, 11.0, 13.0, 8.0])
    spatial = archive(["b", "a"], "tail_spatial_stack", [21.0, 30.0])
    labels, addition = aligned_bank(
        "spatial", spatial, "6", original["ids6"], original["anchors6"], scored
    )
    assert labels == ["spatial/tail_spatial_stack"] and addition[0, 0, 0] == 21.0


def test_crossed_cluster_weights_and_reconstructed_target_match_literal_loop():
    raw = np.array([[[0.0], [2.0], [np.nan]], [[4.0], [np.nan], [3.0]]])
    p = np.array([[[0.0], [3.0]], [[4.0], [2.0]], [[3.0], [6.0]]])
    rc = np.array([[2, 0], [1, 1], [0, 2]])
    other = np.array([[3.0, 0.0, 1.0], [2.0, 1.0, 3.0], [2.0, 0.0, 2.0]])
    got = crossed_losses(raw, p, rc, other)
    expected = []
    for mult, weight in zip(rc, other):
        total = np.zeros(2)
        den = 0.0
        for j in range(len(p)):
            use = np.isfinite(raw[:, j, 0])
            a = mult[use]
            if not np.any(a):
                continue
            y = np.average(raw[use, j, 0], weights=a)
            w = a.mean() * weight[j]
            total += w * abs(p[j, :, 0] - y)
            den += w
        expected.append(total / den)
    np.testing.assert_allclose(got, expected)
