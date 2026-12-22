import numpy as np
import pytest

from repeat_turnover_babraham_backbone_repeatability import compare, index_peptides


def test_duplicate_gene_backbone_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        index_peptides([["A", "A1", 0.1], ["A", "A1", 0.2]])


def test_identical_panel_and_shared_sequences_are_used():
    a = {
        "X": {"P": 0.1, "Q": 0.3, "R": 0.9},
        "Y": {"Z": 0.2, "S": 0.4},
        "W": {"H": 0.01, "I": 0.05},
        "one_shared": {"A": 0.1, "B": 0.4},
    }
    b = {
        "X": {"P": 0.1, "Q": 0.3, "T": 0.0},
        "Y": {"Z": 0.2, "S": 0.4},
        "W": {"H": 0.01, "I": 0.05},
        "one_shared": {"A": 0.1, "C": 0.3},
    }
    group = {"X": (0.25, 0.3), "Y": (0.3, 0.4), "W": (0.02, 0.02)}
    report = compare(a, b, {"MS1": group, "MS2": group})
    assert report["eligible_same_panel_genes"] == 3
    assert report["shared_backbones_in_primary_panel"] == 6
    assert report["estimates"]["matched_native"]["mean_absolute_difference"] == 0
    assert report["estimates"]["all_native"]["mean_absolute_difference"] == pytest.approx(
        0.2 / 3
    )
    assert np.isclose(report["all_minus_matched_mean_absolute_difference"], 0.2 / 3)
