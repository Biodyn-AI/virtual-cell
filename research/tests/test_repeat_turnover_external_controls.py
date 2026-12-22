import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_external_controls import encode_predictions, masks


def test_forbid_late_query_use_and_order_predictions():
    f = {
        "anchor": np.array([True, True, False]),
        "y": np.array([0.3, np.nan, np.nan]),
        "group": np.array(["A", "B", "C"]),
    }
    fit, held = masks(f)
    assert fit.tolist() == [True, False, False] and held.tolist() == [
        False,
        False,
        True,
    ]
    f["y"][2] = 0.5
    with pytest.raises(ValueError, match="held"):
        masks(f)
    a = encode_predictions({"one": np.array([-0.1, 0.3]), "two": np.array([1.2, 0.4])})
    assert np.allclose(a["values"], [[0, 1], [0.3, 0.4]])
