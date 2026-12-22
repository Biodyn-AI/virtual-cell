"""Prefix and physical-field tests for the independently acquired live-reporter assay."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dynamics_reporter_data import samples


def test_future_fluorescence_cannot_change_forecast_covariates():
    points = {i: np.array([10.0 + i, 22.0 - i]) for i in range(15)}
    a = samples(points, 0, 14, 6, 0)
    changed = {i: (v if i <= 4 else v + 100) for i, v in points.items()}
    b = samples(changed, 0, 14, 6, 0)
    e = next(row for row in a if row[0] == 4)
    d = next(row for row in b if row[0] == 4)
    assert np.array_equal(e[1], d[1])
    assert e[2] == d[2] == 1
    assert np.all(d[3] - e[3] == 100)
    assert next(row for row in a if row[0] == 7)[2] == 0


def test_missing_points_and_cycle_boundaries_are_preserved():
    points = {i: np.ones(2) for i in range(18) if i != 6}
    rows = samples(points, 2, 16, 8, 2)
    assert [r[0] for r in rows] == [9, 10, 11, 12, 13, 14]
    assert list(rows[0][1][:1]) == [7]
