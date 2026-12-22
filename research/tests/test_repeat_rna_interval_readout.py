import pytest

from repeat_rna_interval_readout import aligned_segments, conversion_counts


def test_excludes_soft_clips_insertions_and_deleted_reference_bases():
    assert aligned_segments(10, "1S2M1I1M2D2M", 7) == [(10,12,1), (12,13,4), (15,17,5)]
    with pytest.raises(ValueError):
        aligned_segments(10, "5M", 4)


def test_clips_conversion_to_interval_and_uses_reverse_strand_complement():
    ref = "TTATTGAA"
    fetch = lambda a,b: ref[a:b]
    regions = aligned_segments(0,"8M",8)
    assert conversion_counts(regions,"CTACC GGG".replace(" ",""),fetch,False,1,5)==(3,2)
    assert conversion_counts(regions,"TTGTTGGA",fetch,True,2,7)==(2,2)
