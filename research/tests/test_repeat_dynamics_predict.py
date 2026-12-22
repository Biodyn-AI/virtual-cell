"""Public inputs carry only measurements available at issue time."""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dynamics_predict import design


def test_order_and_missing_peer_history():
    x = design("reporter", [dict(age_hours=4, red=[1, 2, 3], green=[8, 7, 6])])
    assert np.array_equal(x, [[4, 1, 8, 2, 7, 3, 6]])
    row = design(
        "interval", [dict(hours_since_g1_exit=4, previous_g1_hours=7, peer_count=0)]
    )[0]
    assert np.isnan(row[2]) and row[3] == 0
    with pytest.raises(ValueError):
        design(
            "interval",
            [dict(hours_since_g1_exit=-1, previous_g1_hours=7, peer_count=0)],
        )
