import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_score_observed_physical_pair_keeps_its_gene_index_and_both_predictors():
    from repeat_turnover_reference_score import losses

    q = np.array([[0.2, 0.6], [0.3, 0.7], [np.nan, np.nan]])
    pred = np.array([[0.35, 0.8], [0.45, 0.8], [0.4, 0.4]])
    row = losses(q, pred, ["one", "two"], ["one"])
    assert row["paired_genes"] == 2
    assert np.isclose(row["mae"]["one"], 0.05)
    assert np.allclose(row["physical_mae"]["one"], [0.15, 0.25])
    q[2, 0] = 0.4
    with pytest.raises(ValueError, match="one-sided"):
        losses(q, pred, ["one", "two"], ["one"])
