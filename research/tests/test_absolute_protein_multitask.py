from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from absolute_protein_multitask import absolute_candidates, certified_receiver


def test_condition_correction_predicts_copies_without_receiver_input():
    assert absolute_candidates(100, 50, 200) == {"native": 50, "donor": 200, "condition_corrected": 100, "compromise": 100}
    with pytest.raises(ValueError):
        absolute_candidates(0, 10, 1)


def test_receiver_requires_all_family_members_and_unique_matching_accession():
    labels = {"X": "P1", "Y": "P2"}
    rows = [{"gene": "X", "base accession": "P1", "cn": "10", "unique peptides": "3"},
            {"gene": "Y", "base accession": "P2", "cn": "15", "unique peptides": "2"}]
    assert certified_receiver(rows, labels) == 25
    assert certified_receiver(rows[:1], labels) is None
    assert certified_receiver(rows + [rows[0]], labels) is None


def test_unreported_peptide_uniqueness_is_explicitly_unscorable():
    rows = [{"gene": "X", "base accession": "P1", "cn": "10", "unique peptides": "null", "peptides": "3"}]
    assert certified_receiver(rows, {"X": "P1"}) is None
    assert certified_receiver(rows, {"X": "P1"}, "peptides") == 10
