from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_cell_labels_fraction_and_matched_baseline_changes():
    from review_paul_cdk2_activity import summarize_traces
    cells = [(1, 1, [0.3, 0.8]), (2, 0, [0.4, "NaN"]), (3, 0, ["NaN", 0.5])]
    summary = summarize_traces(cells, [0., 6.], [0, 6])
    assert summary["cycling"] == 1
    assert summary["cells"] == 3
    assert summary["cycling_fraction"] == pytest.approx(1 / 3)
    assert summary["hours"]["6"]["observed"] == 2
    assert summary["hours"]["6"]["matched_baseline"] == 1
    assert summary["hours"]["6"]["median_activity"] == pytest.approx(.65)
    assert summary["hours"]["6"]["median_within_cell_change"] == pytest.approx(.5)


def test_duplicate_cells_and_unclassified_outcomes_are_rejected():
    from review_paul_cdk2_activity import summarize_traces
    for cells in ([(1, 1, [.3]), (1, 0, [.4])], [(1, None, [.5])]):
        with pytest.raises(ValueError):
            summarize_traces(cells, [0.], [0])


def test_source_columns_keep_unequal_denominators_and_signed_readings():
    from review_paul_cdk2_activity import pool
    assert pool([1, None, -1, 3]) == {"number_measured": 3, "mean": 1.0, "median": 1.0}
    with pytest.raises(ValueError):
        pool([None, float("nan")])


def test_rate_balance_reports_disagreement_and_missing_components():
    from review_paul_cdk2_activity import rate_balance
    rows = [(56, "EV", 12, 4, 8), (57, "EV", 12, 4, None), (59, "siPFKFB3", 31.58, 20.24, 10.34)]
    audit = rate_balance(rows)
    assert audit["complete_triplets"] == 2
    assert audit["incomplete"][0]["row"] == 57
    assert audit["above_rounding_tolerance"] == [{"row": 59, "condition": "siPFKFB3", "residual": 1.0}]
