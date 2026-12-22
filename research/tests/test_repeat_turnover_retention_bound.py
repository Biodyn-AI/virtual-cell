"""Finite-panel bounds must use the same measured proteins at both laboratories."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from repeat_turnover_retention_bound import bound


def test_attained_bound_and_fair_comparators():
    measured = np.array([[.2, .8], [.4, .6], [np.nan, .99], [.01, np.nan]])
    forecast = np.array([[.5, .2, .8], [.5, .4, .6], [0, 0, 0], [1, 1, 1]])
    row = bound(measured, forecast, ['nominee', 'left', 'right'])
    assert row['genes'] == 2
    assert row['minimum_common_mae'] == pytest.approx(.2)
    assert row['attaining_midpoint_mae'] == pytest.approx(.2)
    assert row['best_competitor_mean_mae'] == 0
    assert row['site_competitors'] == ['left', 'right']
    assert row['philadelphia_greater'] == 2
