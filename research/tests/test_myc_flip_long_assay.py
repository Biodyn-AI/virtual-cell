import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_exact_primer_and_internal_probe_with_orientation_and_late_forward_site():
    from review_myc_flip_long_assay import spans, reverse
    # The reverse complement of the reverse primer is TCC; the probe may bind either strand.
    seq = "GGACAAAATCCTTCACCGTTCC"
    assert 9 in spans(seq,"ACA","GGA","AAA")
    assert 9 in spans(reverse(seq),"ACA","GGA","TTT")
    assert 9 in spans("GGACAAAATCCTTCACCGTTCC","CAC","GGA","ACG")
    assert spans("ACATCCAAA","ACA","GGA","AAA") == []
