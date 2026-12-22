import numpy as np
import pandas as pd
from repeat_morphology_mass_models import balanced, features, physical_growth


def test_density_area_law_is_translation_invariant_and_weight_groups_are_physical():
    rows = []
    for j in range(12):
        r = {
            "site": "York" if j < 9 else "Utah",
            "date": "day" + str(j // 3),
            "well": "A1",
            "drug": "docetaxel",
            "dose_uM": 1.0,
            "decision_hours": 2.0,
        }
        for i in range(5):
            r.update(
                {
                    f"time{i}": i / 2,
                    f"area{i}": 12 + i + j / 7,
                    f"mass{i}": 18 + i + j / 3,
                    f"x{i}": j + i,
                    f"y{i}": i / 3,
                }
            )
        rows.append(r)
    df = pd.DataFrame(rows)
    x = features(df)
    w = balanced(df)
    assert np.isclose(w[:9].sum(), 0.5) and np.isclose(w[9:].sum(), 0.5)
    y = np.linspace(0.1, 0.45, 8)
    p = physical_growth(x, np.arange(8), y, np.arange(8, 12), np.full(8, 1 / 8))
    for k in range(5):
        df[f"x{k}"] += 100
    z = features(df)
    np.testing.assert_allclose(x["full"], z["full"])
    assert np.isfinite(p).all() and len(p) == 4
