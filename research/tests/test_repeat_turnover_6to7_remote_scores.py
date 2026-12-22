import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_6to7_remote_scores import physical_errors


def test_remote_errors_average_real_repeats_before_score_and_exclude_missing():
    report = physical_errors(
        [[0.1, 0.3], [None, 0.8], [None, None]], [[0.2, 0.3], [0.7, 0.8], [0.9, 0.9]]
    )
    assert report["measured"] == 2 and report["issued"] == 3
    assert report["mae"] == pytest.approx([0.05, 0.05])
    assert report["bias"] == pytest.approx([-0.05, 0.05])
    assert report["per_physical_mae"][0] == pytest.approx([0.1, 0.2])
    assert report["per_physical_mae"][1] == pytest.approx([0.1, 0])
    assert report["per_physical_counts"] == [1, 2]
