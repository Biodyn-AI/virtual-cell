import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_sparse_physical_scores import score_section


def test_paired_score_uses_same_dishes_and_keeps_missingness():
    pred = np.array([[0.4, 0.7], [0.3, 0.5], [0.8, 0.7]])
    obs = np.array([[0.2, 0.6], [0.3, np.nan], [np.nan, np.nan]])
    found = score_section(
        np.array(["A", "B", "C"]),
        pred,
        obs,
        ["candidate", "other"],
        "candidate",
        ["r1", "r2"],
        {},
        0,
    )
    assert found["issued"] == 3 and found["measured"] == 2
    assert found["all_mae"]["candidate"] == pytest.approx(0)
    assert found["physical_repeat"]["proteins"] == 1
    assert found["physical_repeat"]["mean_other_dishes"] == pytest.approx(0.4)
    assert found["physical_repeat"]["models"]["candidate"] == pytest.approx(0.2)
