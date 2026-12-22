"""Synthetic coordinate, identity and missingness tests for study 632."""
import numpy as np
import pytest

from scripts import systems_chromatin as c


def test_strand_coordinates_and_chromosome_limits():
    assert c.windows(20001, 21000, "+", 50000) == (
        (19000, 21001), (19750, 20251), (9000, 11001))
    assert c.windows(20001, 21000, "-", 50000) == (
        (19999, 22000), (20749, 21250), (29999, 32000))
    assert c.windows(1001, 2000, "+", 3000)[2] is None
    assert c.windows(1000, 2000, "+", 3000)[0] is None
    for args in [(2001, 1000, "-", 3000), (1, 50, ".", 100), (1, 500, "+", 100)]:
        with pytest.raises(ValueError):
            c.windows(*args)


def test_require_unique_matched_locus_and_grch38():
    entry = dict(Ensembl_nuc="ENST1.7", Ensembl_Gene="ENSG1.2",
                 GRCh38_chr="NC_000001.11", chr_start="3456",
                 chr_end="4567", chr_strand="+")
    transcript = ("ENSG1.2", "1", 3456, 4567, "+")
    reference = {"ENST1.7": [transcript]}

    def reason(matches, ensembl="ENSG1", chromosome="1", gtf=reference):
        return c.match(matches, ensembl, chromosome, gtf)

    assert reason([entry]) == "eligible"
    assert reason([]) == "no_select"
    assert reason([entry, entry]) == "ambiguous"
    assert reason([entry], "ENSG2") == "ensembl_mismatch"
    assert reason([entry], "") == "missing_ensembl"
    assert reason([entry], chromosome="Y") == "excluded_chr"
    for other in ("NC_000001.10", "NW_001.1", "NC_000002.12"):
        assert reason([dict(entry, GRCh38_chr=other)]) == "chromosome_mismatch"
    assert reason([entry], gtf={}) == "gtf_mismatch"
    assert reason([dict(entry, chr_end="4566")]) == "gtf_mismatch"
    assert reason([entry], gtf={"ENST1.7": [transcript]*2}) == "gtf_mismatch"


def test_union_boundary_and_missingness():
    peaks = [(3, 10, 4), (10, 15, 3), (10, 15, 6), (11, 12, 8),
             (14, 17, 7), (18, 19, 1), (20, 23, 30)]
    assert c.intersect((10, 20), peaks) == (8, 5, 8)
    assert c.intersect((11, 12), peaks) == (1, 3, 8)
    empty = c.intersect((23, 24), peaks)
    assert empty[:2] == (0, 0) and np.isnan(empty[2])
    assert np.isnan(c.intersect(None, peaks)).all()


def test_indexed_intersections_match_direct_base_sets():
    rng = np.random.default_rng(632)
    intervals = [(int(x), int(x+y), float(z)) for x,y,z in
                 rng.integers(1, 150, size=(100, 3))]
    spans = [(int(i), int(i+4)) for i in range(330)]
    actual = c.scan(spans + [None], intervals)
    for row, (left, right) in zip(actual, spans):
        hits = [(x, y, z) for x, y, z in intervals if x < right and y > left]
        bases = {j for x,y,_ in hits for j in range(max(x,left), min(y,right))}
        np.testing.assert_equal(row, [len(bases), len(hits), max(
            (z for x,y,z in hits), default=np.nan)])
    assert np.isnan(actual[-1]).all()


def test_shared_tss_window_strict_half_open():
    assert c.shared_windows([(25, 30), (11, 18), (18, 24), (25, 30),
                             (29, 34), (31, 35)]).tolist() == [
                                 True, False, False, True, True, True]


def test_missing_chromosome_is_not_an_absent_peak():
    tracks = {"1": [(1, 150, 3)]}
    assert c.absent("ATAC_low_EGF", tracks, {"1", "X"}) == ["X"]
    with pytest.raises(ValueError):
        c.absent("ATAC_growth", tracks, {"1", "X"})
    with pytest.raises(ValueError):
        c.absent("ATAC_low_EGF", tracks, {"1", "2", "X"})
    values = np.ones((3, 7))
    values[0, 1] = np.nan
    values[1, 1] = 0
    values[2, :] = np.nan
    mask = np.array([True, True, False])
    out = dict(eligible=mask, promoter_shared=~mask, overlap_bp=values,
               core_bp=values, upstream_bp=values, upstream_eligible=mask,
               available=np.isfinite(values))
    summary = c.summarize(out, np.ones(3, bool))
    assert summary["atac_paired"] == 1
    assert summary["either_atac"] == 1
    assert summary["both_atac"] == 0
    assert summary["available"] == [2, 1, 2, 2, 2, 2, 2]
