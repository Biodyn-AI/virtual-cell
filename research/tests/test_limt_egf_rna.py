from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_limt_egf_rna import identities, sequence_changes


def test_ambiguous_transcript_and_controls_are_excluded_from_primary():
    roster = {"A": {"ENST1"}}
    row = dict(ControlType="0", isValid="1", GeneName="A", accessions="ref|NM_1|ens|ENST1")
    assert identities(row, roster) == ("A", True)
    assert identities(dict(row, accessions="ens|ENST1|ens|ENST2"), roster) == ("A", False)
    assert identities(dict(row, ControlType="1"), roster) is None


def test_duplicate_technical_sequences_get_one_vote():
    rows = [("g", "s1", [1,2]), ("g", "s1", [1,2]), ("g", "s2", [1,8])]
    assert np.allclose(sequence_changes(rows)["g"], [2.])
