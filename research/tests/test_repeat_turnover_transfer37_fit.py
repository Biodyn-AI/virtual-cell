import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_transfer37_fit import supported_rows


def test_only_registered_physical_backbones_enter_equal_input_bank():
    raw = pd.DataFrame(
        {
            "gene": ["G", "G", "G", "G"],
            "sequence": ["AAA", "ZZZ", "AAA", "ZZZ"],
            "rep": [1, 1, 2, 2],
            "old": [0.8, 0.4, 0.2, 0.3],
        }
    )
    x = {
        "ids": np.array(["G"]),
        "early": np.array([[0.6, np.nan, np.nan]]),
        "physical": np.array(["1", "2", "3"]),
    }
    o = supported_rows(raw, x)
    assert o.physical.tolist() == ["1", "1"] and np.allclose(o.q6, [0.8, 0.4])
    with pytest.raises(ValueError):
        supported_rows(raw, x | {"early": np.array([[0.8, np.nan, np.nan]])})
