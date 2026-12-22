import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_6to7_coverage import series_coverage


def test_channel_coverage_preserves_unsearched_fractions_and_unique_peptide_support():
    first = {
        "source_search": {"status": "eligible"},
        "peptide_ratios": [["A", "PEP1", 0.9], ["B", "PEP3", 0.8]],
        "channel_traces": [
            ["A", "PEP1", 1200, 0],
            ["B", "PEP3", 1900, 900],
            ["C", "PEP4", 0, 0],
            ["E", "PEP6", 1500, 0],
        ],
    }
    second = {
        "source_search": {"status": "eligible"},
        "peptide_ratios": [["A", "PEP2", 0.8], ["B", "PEP3", 0.7]],
        "channel_traces": [
            ["A", "PEP1", 1000, 1200],
            ["A", "PEP2", 1300, 500],
            ["D", "PEP5", 0, 1800],
        ],
    }
    unsearched = {
        "source_search": {"status": "unavailable_original_search"},
        "peptide_ratios": [],
        "channel_traces": [],
    }
    report = series_coverage([first, second, unsearched])
    assert report["fractions"] == {
        "total": 3,
        "eligible": 2,
        "unavailable_original_search": 1,
    }
    assert report["surveyed_genes"] == 5
    assert report["distinct_gene_sequences"] == 6
    assert report["with_core_ratio"] == {
        "both": 1,
        "old_only": 0,
        "new_only": 0,
        "neither": 0,
    }
    assert report["without_core_ratio"] == {
        "both": 1,
        "old_only": 1,
        "new_only": 1,
        "neither": 1,
    }
