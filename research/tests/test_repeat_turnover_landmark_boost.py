import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_landmark_boost import boosted_names, stack_weights


def test_nonnegative_calibration_weights_prefer_the_actually_accurate_predictor():
    actual = np.linspace(-0.5, 0.5, 20)
    pred = np.column_stack([actual, -actual, np.zeros(len(actual))])
    weights = stack_weights(pred, actual)
    assert np.min(weights) >= 0 and abs(weights.sum() - 1) < 1e-10
    assert weights[0] > 0.999


def test_frozen_original_forest_is_an_ingredient_not_an_accidental_second_name():
    names = boosted_names()
    assert len(names) == 10 == len(set(names))
    assert (
        "oof/best" in names
        and "direct/catboost" in names
        and "direct/forest_96" not in names
    )
