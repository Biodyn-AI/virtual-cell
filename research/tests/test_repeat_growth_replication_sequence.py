import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_growth_replication_sequence import repeat_sequences


class Carry:
    quantiles = (0.5,)

    def predict(self, groups, **kwargs):
        assert not kwargs["cross_learning"]
        return [v[:, -1, None, None] for v in groups]


def test_forecast_averages_nested_wells_as_counts_on_both_scales():
    f = pd.DataFrame(
        {
            "site": ["h"] * 6,
            "line": ["x"] * 6,
            "background": ["c"] * 6,
            "plate": ["a", "a", "a", "b", "b", "b"],
            "acquisition": ["A"] * 3 + ["B"] * 3,
            "drug": ["vehicle", "drug", "drug"] * 2,
            "dose": [0, 1, 1] * 2,
            "count24": [40, 21, 24, 17, 30, 31],
            "count48": [62, 19, 10, 31, 11, 52],
        }
    )
    for log in (False, True):
        rate = repeat_sequences(Carry(), f, log)
        assert len(rate) == 4
        np.testing.assert_allclose(list(rate.values()), 0, atol=2e-6)
