import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from predict_dense_nuclear_growth import predict, pack_training


def test_reject_future_measurements_and_reproduce_registered_mixture_with_mock_regressor():
    g = pd.DataFrame(
        [
            dict(
                site="new",
                plate="p",
                line="L",
                drug="drug",
                dose=1.0,
                state="",
                acquisition="a",
                well="A",
                **{f"count{i}": 64.0 for i in [0, 12, 24, 36, 48]},
            )
        ]
    )
    bank = dict(
        full_X=np.zeros((4, 30)),
        full_y=np.ones(4),
        full_prior=np.zeros(4),
        landmark_X=np.zeros((4, 12)),
        landmark_y=np.full(4, 2.0),
    )

    def reg(x, y, q, w, device, n):
        return {"median": np.full(len(q), y[0])}

    a = predict(g, bank, None, reg)
    assert a.forecast_log2_change.iloc[0] == pytest.approx(0.375)
    assert a.forecast_count72.iloc[0] == pytest.approx(65 * 2**0.375 - 1)
    with pytest.raises(ValueError, match="later"):
        predict(g.assign(count72=65), bank, None, reg)
