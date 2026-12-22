import pandas as pd
import pytest
from predict_nuclear_growth_12h import predict


def test_future_free_deployment_catches_changed_clock_and_preserves_a_stationary_well():
    rows = pd.DataFrame(
        {
            "site": "test",
            "acquisition": "day",
            "line": "line",
            "well": "A1",
            "hour": range(25),
            "count": 32,
        }
    )
    out = predict(rows)
    assert out.shape[0] == 1
    assert out["kinetic_count36"].item() == pytest.approx(32)
    assert out["count_noise_count36"].item() == pytest.approx(32)
    with pytest.raises(ValueError):
        predict(pd.concat([rows, rows.iloc[[0]].assign(hour=36, count=55)]))
