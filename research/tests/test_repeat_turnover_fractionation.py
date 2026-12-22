import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_fractionation import physical_panel, target_decoy_threshold


def test_fdr_threshold_groups_tied_scores_and_penalizes_small_collections():
    assert (
        target_decoy_threshold(
            [(50, False)] * 150 + [(20, False)] * 4 + [(20, True)] * 4
        )
        == 50
    )
    assert target_decoy_threshold([(50, False)] * 10) == float("inf")


def test_fractions_are_not_counted_as_replicates_and_need_two_distinct_sequences():
    pooled = physical_panel(
        [
            {"peptide_ratios": [["A", "PEP1", 0.3], ["B", "PEP1", 0.2]]},
            {"peptide_ratios": [["A", "PEP1", 0.5], ["A", "PEP2", 0.6]]},
        ]
    )
    assert pooled == {"A": 0.5}


def test_unlabelled_search_is_unavailable_for_both_isotope_channels(tmp_path):
    from repeat_turnover_fractionation import search_protocol

    header = """Content-Type: application/x-Mascot; name="parameters"
DB=SwissProt
TAXONOMY=All entries
MODS=
IT_MODS=Oxidation (M)
DECOY=
Content-Type: application/x-Mascot; name="masses"
K=128.094963
R=156.101111
delta1=15.994915,Oxidation (M)
Content-Type: application/x-Mascot; name="unimod"
"""
    p = tmp_path / "search.dat"
    p.write_text(header)
    m = search_protocol(p)
    assert m["status"] == "unavailable_original_search" and m[
        "psm_channel_coverage"
    ] == {"light": False, "heavy": False}
