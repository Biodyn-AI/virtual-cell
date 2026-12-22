import numpy as np
import pytest

from repeat_area_measure import point_sample, geometry, quantify


def test_stratified_points_are_unique_and_cover_known_pixel_population():
    x, y = np.indices((96, 100))
    tile = (x * (y % 11)).astype(float)
    sample = point_sample(tile, "fixed", n=4, margin=12)
    assert sample == point_sample(tile, "fixed", n=4, margin=12)
    assert len(sample) == 12 and len({(p["y"], p["x"]) for p in sample}) == 12
    assert {p["stratum"] for p in sample} == {0, 1, 2}
    assert sum(p["weight"] for p in sample) == pytest.approx(1)


def test_measured_area_quality_preserves_ambiguity_and_sampling_weights():
    actual = np.array([1, 0, -1, 1, 0])
    pred = np.array([1, 0, 1, 0, 0])
    w = np.array([0.05, 0.05, 0.1, 0.4, 0.4])
    result = quantify(actual, pred, w)
    assert result["classifiable"] == 4 and result["true_positives"] == 1
    assert result["visual_area"] == pytest.approx(0.5)
    assert result["machine_area"] == pytest.approx(0.05 / 0.9)
    assert geometry(np.zeros((40, 42)), 4).sum() == 0


def test_reader_choice_retains_diagnostic_ambiguity_and_rejects_sparse_truth():
    from repeat_area_measure import quality

    true = np.array([1] * 14 + [0] * 16 + [-1] * 2)
    pred = np.array([1] * 14 + [0] * 18)
    w = np.ones(len(true))
    score = quality(true, pred, w)
    assert score["accepted"] and score["primary"]["f1"] == 1
    assert score["ambiguous_as_foreground"]["false_negatives"] == 2
    assert not quality(np.array([1, 0]), np.array([1, 0]), np.ones(2))["accepted"]
