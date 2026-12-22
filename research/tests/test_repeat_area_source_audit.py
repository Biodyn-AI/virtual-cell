import pytest
from repeat_area_source_audit import physical_score


def test_point_score_uses_only_classified_pixels_and_original_unequal_weights():
    record = physical_score([1, 1, -1, 0], [1, 0, 1, 1], [0.05, 0.15, 0.3, 0.5])
    assert record["classifiable"] == 3 and record["uncertain"] == 1
    assert (
        record["true_positives"],
        record["false_positives"],
        record["false_negatives"],
    ) == (1, 1, 1)
    assert record["f1"] == 0.5
    assert record["visual_area"] == pytest.approx(0.2 / 0.7)
    assert record["machine_area"] == pytest.approx(0.55 / 0.7)
