import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dense_growth_reliability_score import decision


def test_equal_competitor_limits_positive_conditional_gain():
    q = np.array([[0.1, 0.1, 0.3], [0.2, 0.2, 0.3], [0.1, 0.1, 0.3]])
    d = decision(q[0], q, [True, False, True], 0, ["p", "copy", "distinct"])
    assert d["all_other"]["adjusted_lower"] == 0
    assert d["distinct"]["adjusted_lower"] > 0
    assert d["ties"] == ["copy"]
