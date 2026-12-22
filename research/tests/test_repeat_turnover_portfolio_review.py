import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_reorder_score_keeps_individual_and_gene_median_errors_distinct():
    from repeat_turnover_portfolio_review import audit, ordered

    ids = np.array(["A", "B", "C"])
    rows = ordered(np.array(["C", "A", "B"]), ids)
    assert rows.tolist() == [1, 2, 0]
    with pytest.raises(ValueError):
        ordered(np.array(["C", "A", "A"]), ids)
    report = audit(
        np.array([[0.2, 0.8], [0.8, np.nan], [np.nan, np.nan]]),
        np.array([[0.5, 0.4], [0.8, 0.7], [0.3, 0.5]]),
        ["p", "q"],
        ["d1", "d2"],
        ["cult", "cult"],
    )
    assert report["observed"] == 2
    assert report["median_mae"]["p"] == 0 and np.isclose(report["median_mae"]["q"], 0.1)
    assert np.isclose(report["repeatability"]["cult"]["direct_repeat_mae"], 0.6)
    assert np.isclose(report["single_physical"]["d1"]["mae"]["p"], 0.15)
