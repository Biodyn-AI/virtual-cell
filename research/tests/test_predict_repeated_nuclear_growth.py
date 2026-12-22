import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from predict_repeated_nuclear_growth import predict


def test_single_acquisition_reports_technical_coverage_without_inventing_peers():
    f = pd.DataFrame(
        {
            "site": ["h"] * 4,
            "line": ["x"] * 4,
            "background": ["c"] * 4,
            "plate": ["p"] * 4,
            "drug": ["vehicle", "vehicle", "agent", "agent"],
            "dose": [0, 0, 1, 1],
            "well": ["a", "b", "c", "d"],
            "acquisition": ["p"] * 4,
            "count24": [99] * 4,
            "count48": [199, 199, 99, 99],
        }
    )
    row = predict(f).query("dose>0").iloc[0]
    assert (
        row.forecast_log2_change,
        row.forecast_count72,
        row.technical_wells,
        row.independent_acquisition_count,
    ) == (0.0, 99.0, 2, 1)
    with pytest.raises(ValueError, match="72"):
        predict(f.assign(count72=1))
    with pytest.raises(ValueError, match="dose"):
        predict(f.assign(dose=np.inf))
