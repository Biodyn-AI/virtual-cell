import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from repeat_mcf10a_grcalculator import evaluate, inputs


def test_pooled_fit_preserves_series_and_requires_interior_queries(tmp_path):
    anchors = pd.DataFrame(
        [
            [site, rep, drug, dose, 100 + i, 10, 40, 0.6, 25]
            for i, (site, rep, drug, dose) in enumerate(
                ("A", rep, "x", dose) for rep in ("a", "b") for dose in (1, 3, 10)
            )
        ],
        columns="site repeat drug dose source_row time0 control gr count".split(),
    )
    targets = anchors.iloc[[0, 3]].drop(columns=["gr", "count"]).copy()
    targets["source_row"] += 100
    targets["dose"] = [5, 5]
    anchors.to_csv(tmp_path / "calibration.csv", index=False)
    targets.to_csv(tmp_path / "targets.csv", index=False)
    a, q = inputs(tmp_path)
    assert a["separate"].nunique() == 2 and a["pooled"].nunique() == 1
    assert q.source_row.tolist() == [200, 203]
    targets.loc[targets.index[0], "dose"] = 1
    targets.to_csv(tmp_path / "targets.csv", index=False)
    with pytest.raises(ValueError, match="visible"):
        inputs(tmp_path)


def test_native_prediction_preserves_fitted_flat_and_sigmoid():
    parameters = pd.DataFrame(
        {
            "flat": [True, False],
            "constant": [1.01, np.nan],
            "infimum": [-1, -0.5],
            "slope": [0.01, 2],
            "midpoint": [0, 2],
        }
    )
    np.testing.assert_array_equal(
        evaluate(np.array([2.0, 2.0]), parameters), [1.01, 0.25]
    )
