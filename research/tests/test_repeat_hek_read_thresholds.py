from types import SimpleNamespace
import numpy as np


def test_independent_readers_handle_strand_insertions_and_ambiguous_genes():
    from repeat_hek_read_thresholds import count_libraries
    reference = {"chr1": "TTTTAAAA" + "T"*16}
    regions = {"a": ("chr1", 0, 4, "+"), "b": ("chr1", 4, 8, "-"),
               "c": ("chr1", 10, 14, "+"), "d": ("chr1", 12, 16, "+")}
    def read(name, start, calls, reverse, cigar, pairs, unique):
        return SimpleNamespace(query_name=name, query_sequence=calls, reference_name="chr1",
            reference_start=start, is_reverse=reverse, cigarstring=cigar,
            is_secondary=False, is_supplementary=False, is_unmapped=False,
            get_tag=lambda key: 1 if unique else 2, get_aligned_pairs=lambda matches_only: pairs)
    forward = read("one", 0, "CCTAC", False, "3M1I1M", [(0,0),(1,1),(2,2),(4,3)], True)
    reverse = read("two", 4, "GGAA", True, "4M", list(enumerate(range(4,8))), False)
    ambiguous = read("amb", 11, "CCC", False, "3M", list(enumerate(range(11,14))), True)
    by_name = {"one": 0, "two": 1, "amb": 0}
    tables = [count_libraries([forward,reverse,ambiguous], dict(by_name), 2, regions,
                             lambda c,s,e: reference[c][s:e], encoding) for encoding in ("pairs","cigar")]
    np.testing.assert_array_equal(tables[0], tables[1])
    np.testing.assert_array_equal(tables[0][0,0,1], [1,4,3,1,1,1])
    np.testing.assert_array_equal(tables[0][1,1,0], [1,4,2,1,1,0])
    assert not tables[0][1,1,1].any() and not tables[0][:,2:].any()
