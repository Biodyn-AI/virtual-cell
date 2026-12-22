import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_growth_replication_seal import native_table


def test_partial_original_comparator_is_assigned_by_the_complete_physical_key(tmp_path):
    keys = {
        "site": np.array(["a", "b"]),
        "plate": np.array(["1", "2"]),
        "line": np.array(["x", "y"]),
        "drug": np.array(["d", "e"]),
        "dose": np.array([0.1, 0.2]),
    }
    p = tmp_path / "joint.csv"
    row = {k: v[0] for k, v in keys.items()}
    row["phenopop/joint"] = 0.8
    pd.DataFrame([row]).to_csv(p, index=False)
    m = native_table(p, keys)
    np.testing.assert_equal(m["phenopop/joint"], [0.8, np.nan])
    pd.DataFrame([row, row]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        native_table(p, keys)
