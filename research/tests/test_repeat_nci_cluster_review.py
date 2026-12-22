import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_nci_cluster_review import weights_for_well, concentration
from repeat_matrix_score import pair_weights


def test_tail_gate_blends_the_original_with_alternates_and_respects_drug_symmetry():
    from repeat_nci_cluster_review import gate
    doses = np.array([[80., 110.], [120., 60.], [120., 150.]])
    original = np.full(3, 10.)
    alternatives = np.array([[0., 20.]]*3)
    forecast = gate(doses, original, alternatives)
    np.testing.assert_equal(forecast, [[10.,10.], [5.,15.], [0.,20.]])
    np.testing.assert_equal(gate(doses[:, ::-1], original, alternatives), forecast)


def test_well_average_cancels_the_pair_balancing_even_when_a_cluster_repeats():
    pairs = np.array(["a", "a", "b", "c"])
    loss = np.array([[1., 6.], [3., 8.], [1., 9.], [4., 7.]])
    multiplier = np.array([4, 2, 1, 0])
    augmented = weights_for_well(loss, pairs)
    sample = np.average(augmented, weights=multiplier*pair_weights(pairs), axis=0)
    expected = np.average(loss, weights=multiplier, axis=0)
    np.testing.assert_allclose(sample[:-1] / sample[-1], expected)


def test_concentration_distinguishes_one_dominant_line_from_four_equally_weighted():
    names = np.array(["A", "B", "C", "D"])
    weights = np.array([4., 1., 1., 2.])
    report = concentration(names, weights)
    assert report["maximum"] == .5
    assert report["largest"] == "A"
    assert report["effective_clusters"] < concentration(names, np.ones(4))["effective_clusters"]
