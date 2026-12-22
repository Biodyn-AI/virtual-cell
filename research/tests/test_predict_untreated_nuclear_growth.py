import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from predict_untreated_nuclear_growth import predict


def test_distinct_untreated_wells_survive_same_condition_and_no_late_column():
    g = pd.DataFrame(
        {
            "site": ["new"] * 2,
            "plate": ["p"] * 2,
            "line": ["x"] * 2,
            "well": ["A1", "A2"],
        }
    )
    for j, t in enumerate((0, 12, 24, 36, 48)):
        g[f"count{t}"] = [(4.0 * 2 ** (0.25 * j)) - 1, 2.0]
    r = predict(g)
    assert r.well.tolist() == ["A1", "A2"]
    assert np.allclose(r.quarter_log2_change, [0.5, 0.0])
    assert np.allclose(r.quarter_count72, [4.0 * 2**1.5 - 1, 2.0])
    with pytest.raises(ValueError, match="later"):
        predict(g.assign(count72=[0, 0]))
    with pytest.raises(ValueError, match="physical"):
        predict(pd.concat([g, g]))
