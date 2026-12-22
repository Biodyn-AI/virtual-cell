import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_sparse_growth_sequence import predict


class LastValue:
    quantiles = (0.5,)

    def predict(self, groups, **kwargs):
        assert kwargs["prediction_length"] == 1 and not kwargs["cross_learning"]
        return [v[:, -1, None, None] for v in groups]


def test_constant_level_is_zero_future_change_with_two_observations():
    meta = {
        "site": np.array(["Lab"] * 3),
        "plate": np.array(["p"] * 3),
        "line": np.array(["c"] * 3),
        "drug": np.array(["control", "x", "x"]),
        "dose": np.array([0.0, 1.0, 2.0]),
        "count24": np.array([30.0, 20.0, 10.0]),
        "count48": np.array([50.0, 21.0, 2.0]),
    }
    for grouped in (False, True):
        for raw in (False, True):
            np.testing.assert_allclose(
                predict(LastValue(), meta, grouped, raw), 0, atol=1e-6
            )
