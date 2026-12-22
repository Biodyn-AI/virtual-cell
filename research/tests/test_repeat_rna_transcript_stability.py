import numpy as np
import pytest

from repeat_rna_transcript_stability import transcript_priors


def test_each_study_votes_once_and_observations_take_precedence():
    rates = [[0, 2, 1], [6, np.nan, np.nan], [np.nan, np.nan, np.nan]]
    annotation = [[0, 1], [2, 3], [0, 1]]
    measured, filled, support = transcript_priors(rates, annotation, neighbors=1)
    np.testing.assert_array_equal(measured, [1, 6, 0])
    np.testing.assert_array_equal(filled, [1, 6, 1])
    np.testing.assert_array_equal(support, [3, 1, 0])


def test_boundary_ties_are_invariant_to_donor_order():
    rates = np.array([[-2], [4], [np.nan], [np.nan]])
    annotation = np.array([[1], [3], [2], [np.nan]])
    _, filled, _ = transcript_priors(rates, annotation, neighbors=1)
    wanted = [-2, 4, 1, 0]
    np.testing.assert_allclose(filled, wanted)
    order = [2, 1, 0, 3]
    _, shuffled, _ = transcript_priors(rates[order], annotation[order], neighbors=1)
    np.testing.assert_allclose(shuffled, np.asarray(wanted)[order])


def test_missing_external_evidence_and_duplicate_annotations():
    _, filled, seen = transcript_priors([[np.nan], [np.nan]], [[0], [1]], neighbors=8)
    np.testing.assert_array_equal(filled, [0, 0])
    np.testing.assert_array_equal(seen, [0, 0])
    _, filled, _ = transcript_priors([[1], [3], [np.nan]], [[7], [7], [7]], neighbors=1)
    assert filled[-1] == 2


def test_rejects_misaligned_inputs_and_infinite_evidence():
    with pytest.raises(ValueError):
        transcript_priors([[1], [2]], [[3]], neighbors=1)
    with pytest.raises(ValueError):
        transcript_priors([[np.inf]], [[2]], neighbors=1)
    with pytest.raises(ValueError):
        transcript_priors([[0]], [[2]], neighbors=0)
