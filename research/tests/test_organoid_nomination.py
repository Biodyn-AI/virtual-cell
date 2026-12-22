from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from organoid_nomination import membership, reference, gaussian_risk, kernel_weights


def test_boundary_ties_receive_the_correct_expected_budget():
    scores = np.array([[4.0, 2.0, 2.0, 0.0], [3.0, 3.0, 3.0, 3.0]])
    weights = membership(scores, 2)
    np.testing.assert_allclose(weights, [[1, 0.5, 0.5, 0], [0.5] * 4])
    assert np.sum(weights[0] * weights[1]) == pytest.approx(1.0)


def test_gene_scale_floors_constant_targets():
    ref, scale = reference(np.array([[0.0, 4.0, 3.0], [1.0, 4.0, 4.0], [2.0, 4.0, 6.0]]))
    np.testing.assert_allclose(ref, [1, 4, 4])
    assert np.all(scale > 0)


def test_probability_threshold_matches_the_fixed_expected_number_of_hits():
    p = gaussian_risk(np.array([[0.0, 1.0, -1.0, 2.0]]), np.array([1.0, 2.0, 0.5, 1.0]), 2)
    assert p.sum() == pytest.approx(2.0, abs=1e-4)
    assert p[0, 2] < p[0, 3]


def test_patient_kernel_ridge_returns_constant_label_for_all_queries():
    gram = np.array([[1.0, 0.2], [0.2, 1.0]])
    cross = np.array([[0.3, 0.5], [0.1, 0.1]])
    np.testing.assert_allclose(kernel_weights(gram, cross) @ np.ones(2), 1.0)


def test_two_control_classes_map_to_their_development_medians():
    from organoid_nomination_minipool import control_map

    cls = np.array(
        ["Positive_control", "Positive_control", "Negative_control", "Negative_control", "Test_gene"]
    )
    mapped, _, _ = control_map(
        np.array([-4.0, -2.0, 1.0, 3.0, 8.0]), np.array([-2.0, -1.0, -1.0, 1.0, 9.0]), cls
    )
    assert np.median(mapped[:2]) == pytest.approx(-1.5)
    assert np.median(mapped[2:4]) == pytest.approx(0.0)


def test_swapping_predictions_between_peers_removes_identity_advantage():
    from organoid_nomination_specificity import mismatch

    y = np.eye(4, dtype="f4")
    z = mismatch(y, y, np.array(["A", "A", "B", "C"]))
    assert z["matched_tissue"]["patients_with_comparator"] == 2
    assert z["matched_tissue"]["expected_other_patient"] == 0.0
    assert z["matched_tissue"]["actual"] == 1.0
    shared = np.ones((4, 4), dtype="f4")
    equal = mismatch(shared, y, np.array(["A", "A", "B", "C"]))
    assert equal["all_patients"]["gain"] == 0
