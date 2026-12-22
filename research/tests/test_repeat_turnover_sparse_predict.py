import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_sparse_predict import calibration_weights


def test_repeated_calibration_errors_favor_the_more_predictive_component():
    y = np.linspace(0.2, 0.8, 100)
    oof = np.column_stack([y + 0.2, y, y - 0.05])
    weights = calibration_weights(oof, y, np.ones(100, bool))
    assert np.isclose(weights.sum(), 1.0) and min(weights) >= 0
    assert np.mean(abs(oof @ weights - y)) < 0.01
    with pytest.raises(ValueError, match="finite"):
        calibration_weights(oof, np.full(100, np.nan), np.ones(100, bool))
