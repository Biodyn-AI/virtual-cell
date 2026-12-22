from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_tgfb_cross_lab import paired_clock, sum_transcripts


def test_original_pairs_keep_different_control_levels():
    assert paired_clock([2., 12., 3., 11.], [(0, 2), (1, 3)]) == [1., -1.]


def test_count_and_tpm_are_pooled_only_for_matching_transcript_ids():
    rows = [{"target_id": "ENST1.1", "est_counts": "9", "tpm": "1.5"},
            {"target_id": "ENST2", "est_counts": "10", "tpm": "2.5"},
            {"target_id": "ENST3", "est_counts": "400", "tpm": "80"}]
    assert sum_transcripts(rows, {"ENST1": "G", "ENST2": "G"})["G"] == [19., 4., 2]
    with pytest.raises(ValueError):
        sum_transcripts(rows + [rows[0]], {"ENST1": "G"})
