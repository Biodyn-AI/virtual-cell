import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_peptide_turnover_time_control import apply_physical


def test_source_time_control_collapses_backbones_then_dishes_and_ignores_absent_dishes():
    class Linear:
        def predict(self, x):
            return np.asarray(x).reshape(-1) * 0.5

    import pandas as pd

    src = pd.DataFrame(
        {
            "gene": ["A", "A", "A", "B"],
            "physical": ["first", "first", "second", "second"],
            "q6": [0.2, 0.6, 1, 0.4],
        }
    )
    a = apply_physical(src, ["B", "A"], {"isotonic": Linear()})
    assert a["isotonic"][0] == pytest.approx(0.2)
    assert a["isotonic"][1] == pytest.approx((0.2 + 0.5) / 2)
