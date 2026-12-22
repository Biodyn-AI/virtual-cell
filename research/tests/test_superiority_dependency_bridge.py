from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from superiority_dependency_bridge import (
    family_bucket,
    positive_response,
    inferred_targets,
    select_blend,
)


def test_inferred_targets_keep_measured_landmarks_and_learn_only_from_source():
    rng = np.random.default_rng(42)
    landmarks = rng.normal(size=(90, 2))
    dependencies = np.c_[landmarks[:, 0], 3 * landmarks[:, 1]]
    query = np.array([[1.0, -2.0], [1.0, 2.0]])
    forecasts = inferred_targets(landmarks, dependencies, query, np.array([0, -1]))
    np.testing.assert_array_equal(forecasts[:, 0], query[:, 0])
    assert forecasts[1, 1] > forecasts[0, 1] + 4


def test_inhibitor_relation_cannot_reverse_or_mix_compounds():
    values = np.linspace(-2, 2, 81)
    x = np.c_[values, values]
    y = np.c_[3 * values, -3 * values]
    y[:2, 0] = np.nan
    pred = positive_response(x, y, np.array([[-1.0, -1.0], [1.0, 1.0]]))
    assert pred[1, 0] - pred[0, 0] > 4
    assert pred[0, 1] == pytest.approx(pred[1, 1])


def test_blend_uses_historical_outcomes_and_handles_missing_drugs():
    y = np.tile(np.arange(20)[:, None], (1, 2)).astype(float)
    y[0, 1] = np.nan
    good = np.nan_to_num(y)
    w = select_blend(y, good + 10, good)
    assert np.all((w > 0.5) & (w <= 1))
    assert family_bucket("PT-a") == family_bucket("PT-a")
    assert len({family_bucket(str(i)) for i in range(500)}) == 10
