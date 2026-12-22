from repeat_hek_alignment_recount import build_index, count_region, eligible_intervals


def small_reference(chrom, lo, hi):
    return "ATTTCGTTAA"[lo:hi]


def test_ambiguous_genes_and_skipped_reference_positions():
    rows = [
        "chr1\t1\t4\tENSG1.2\t0\t+",
        "chr1\t1\t4\tENSG1.9\t0\t+",
        "chr1\t4\t8\tENSG2_a\t0\t+",
        "chr1\t8\t10\tENSG3\t0\t-",
        "chr1\t8\t10\tENSG4\t0\t+",
        "chr1\t9\t10\tENSG4\t0\t+",
    ]
    regions = eligible_intervals(rows)
    assert list(regions) == ["ENSG1", "ENSG2", "ENSG3"]
    table = build_index(regions, small_reference)
    pairs = [(1, 0), (2, 1), (4, 3), (5, 9)]
    assert count_region(table["chr1", "+"], pairs, "ACTGCC", False) == (0, 2, 1)
    assert count_region(table["chr1", "+"], [*pairs[:3], (5, 6)], "ACTGCC", False) is None
    assert count_region(table["chr1", "-"], pairs, "ACTGCG", True) == (2, 1, 1)


def test_nested_regions_and_half_open_edges():
    intervals = {"ENSG1": ("c", 1, 9, "+"), "ENSG2": ("c", 3, 5, "+")}
    lane = build_index(intervals, small_reference)["c", "+"]
    assert count_region(lane, [(0, 5)], "G", False) == (0, 0, 0)
    assert count_region(lane, [(0, 4)], "G", False) is None
    assert count_region(lane, [(0, 9)], "G", False) is None
