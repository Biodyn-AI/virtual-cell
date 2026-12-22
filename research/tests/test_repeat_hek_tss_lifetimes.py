import numpy as np

from repeat_hek_tss_lifetimes import annotate_start, decay_ratio, transcript_index


def test_stranded_mapping_checks_both_coordinate_conventions_and_the_terminal_base():
    rows = [
        'chr1\tx\ttranscript\t101\t301\t.\t+\t.\tgene_id "ENSG1.2"; transcript_id "ENST1.7";',
        'chr1\tx\ttranscript\t104\t901\t.\t+\t.\tgene_id "ENSG1.2"; transcript_id "ENST2.7";',
        'chr1\tx\ttranscript\t111\t202\t.\t+\t.\tgene_id "ENSG2"; transcript_id "ENST3";',
        'chr1\tx\ttranscript\t105\t300\t.\t-\t.\tgene_id "ENSG3"; transcript_id "ENST4";',
    ]
    index = transcript_index(rows)
    ends = {"ENSG1": ("1", "+", 290, 301), "ENSG3": ("1", "-", 104, 106)}
    info = annotate_start(index, "1", "+", 101, 4, ends)
    assert info == ("ENSG1", False, 2)
    assert annotate_start(index, "1", "+", 105, 8, ends) is None
    assert annotate_start(index, "1", "-", 300, 1, ends) == ("ENSG3", True, 1)


def test_single_lifetime_matches_exponential_and_mixture_changes_with_elapsed_time():
    assert np.isclose(decay_ratio([2], 2, 4), 0.5)
    h = np.array([1.0, 5.0])
    expected = np.exp2(-4/h).sum() / np.exp2(-2/h).sum()
    assert np.isclose(decay_ratio(h, 2, 4), expected)
    assert decay_ratio(h, 2, 4) > decay_ratio(h, 0, 2)
    assert np.isclose(decay_ratio([1e-8], 2, 4), 0)
