import pytest
from repeat_rna_conversion_support import common_conversion_sites


def test_matches_positions_when_only_noninformative_edges_differ():
    seq=b"GGTTGCG"
    assert common_conversion_sites(seq,(0,5),(1,7),"+")==2
    assert common_conversion_sites(seq,(0,3),(3,7),"+")==0
    assert common_conversion_sites(seq,(1,4),(1,5),"+")==2


def test_equal_t_count_can_hide_different_positions():
    assert common_conversion_sites(b"TTGCT",(0,3),(1,5),"+")==0


def test_negative_strand_counts_reference_a_and_empty_support_is_ineligible():
    assert common_conversion_sites(b"GTAACT",(0,5),(1,6),"-")==2
    assert common_conversion_sites(b"GGGG",(0,4),(1,4),"+")==0


def test_invalid_coordinates_and_strand_fail():
    with pytest.raises(ValueError):
        common_conversion_sites(b"ACGT",(-1,4),(0,4),"+")
    with pytest.raises(ValueError):
        common_conversion_sites(b"ACGT",(1,1),(0,4),"+")
    with pytest.raises(ValueError):
        common_conversion_sites(b"ACGT",(0,4),(0,4),"?")
