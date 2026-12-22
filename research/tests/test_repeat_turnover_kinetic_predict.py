import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_kinetic_predict import predict_table


def test_missing_new_ion_and_input_order():
    f = pd.DataFrame(
        {
            "gene": ["B", "A", "A", "B"],
            "sample": ["s2", "s1", "s2", "s1"],
            "old_fraction": [0.5, 0.75, np.nan, 0.5],
            "old_intensity": [1, 3, 3, 1],
            "new_intensity": [1, 1, 0, 1],
        }
    )
    r = predict_table(f, 6, 24).set_index("gene")
    assert r.loc["A", "forecast_old_fraction"] > 0.75**4
    assert r.loc["B", "forecast_old_fraction"] == 0.5**4
    pd.testing.assert_frame_equal(
        r, predict_table(f.iloc[::-1], 6, 24).set_index("gene")
    )
    with pytest.raises(ValueError):
        predict_table(pd.concat([f, f.iloc[:1]]), 6, 24)
    with pytest.raises(ValueError):
        predict_table(f, 6, 0)
