from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def example():
    return pd.DataFrame(
        {
            "well_id": [f"w{i}" for i in range(24)],
            "lab": "x",
            "date": [f"202401{i // 6 + 1:02d}" for i in range(24)],
            "plate": [f"p{i // 6}" for i in range(24)],
            "donor": [f"d{i // 3 % 2}" for i in range(24)],
            "well": [f"A{i % 6 + 1:02d}" for i in range(24)],
            "culture": [f"d{i // 3 % 2}" for i in range(24)],
            "condition": "untreated_as_reported",
            "role": ["calibration"] * 18 + ["held"] * 6,
            **{f"basal{j}": 100 + np.arange(24) * 2 + j for j in range(3)},
        }
    )


def test_native_forecast_ignores_held_well_responses_when_resolving_donor_and_cell_activity():
    from repeat_fibroblast_respiration_model import design, native_forecast

    r = example()
    tr = np.arange(18)
    q = np.arange(18, 24)
    x, g = design(r)
    y = 0.4 * r.basal1.to_numpy(float)
    y[q] = np.nan
    a, _, _ = native_forecast(r, x, g, y, tr, q)
    y[q] = 1e6
    b, _, _ = native_forecast(r, x, g, y, tr, q)
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert np.isfinite(a["kinetic/donor_condition"]).all()


def test_calibrated_within_well_slope_uses_training_sample_centers():
    from repeat_fibroblast_respiration_model import within_slope

    group = np.repeat([0, 1], 4)
    d = np.tile([-4.0, -1.0, 1.0, 4.0], 2)
    y = np.repeat([25.0, 150.0], 4) + 0.48 * d
    assert within_slope(d, y, group, np.ones(len(y)) / len(y)) == pytest.approx(0.48)


def test_joint_mixture_compares_two_laboratories_on_one_common_simplex():
    from repeat_fibroblast_respiration_model import weights

    y = np.ones(10)
    w = np.full(10, 0.1)
    o = np.column_stack([y + 0.1, y + 0.02, y - 0.02])
    z = weights([(o, y, w, 0.1), (o[:, [2, 1, 0]], y, w, 0.1)])
    assert z.sum() == pytest.approx(1) and np.allclose(z * 20, (z * 20).round())
