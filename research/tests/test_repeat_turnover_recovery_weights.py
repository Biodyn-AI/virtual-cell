import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_recovery_weights_generalize_to_disjoint_folds_when_effect_reverses():
    from repeat_turnover_recovery_weights import calibrated

    x = np.tile(np.array([[-1.0, 0.0, 1.0], [1.0, 0.0, 1.0]]), (40, 1))
    base = np.full(len(x), 0.5)
    low = np.full(len(x), 0.2)
    high = np.full(len(x), 0.8)
    y = np.where(x[:, 0] < 0, 0.35, 0.65)
    bundle = np.column_stack([base, low, high, x])
    got = calibrated(bundle, y, bundle[:2])
    assert got["conditional_weight"][0] < 0.5 < got["conditional_weight"][1]
    assert np.mean(abs(got["conditional"] - y[:2])) < np.mean(
        abs(got["global_grid"] - y[:2])
    )
