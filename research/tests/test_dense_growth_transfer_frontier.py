import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dense_growth_transfer_frontier import summarize


def test_local_only_winner_is_in_denominator_and_one_lab_win_is_insufficient():
    scores = {
        "A": {"stable": 1.1, "spiky": 1.0, "A-only": 0.5},
        "B": {"stable": 1.5, "spiky": 4.0, "B-only": 1.0},
    }
    out = summarize(scores)
    assert out["shared_methods"] == 2
    assert out["ranked"][0]["method"] == "stable"
    assert out["ranked"][0]["worst_ratio"] == pytest.approx(2.2)
    assert out["observed_first_at_every_site"] == []
