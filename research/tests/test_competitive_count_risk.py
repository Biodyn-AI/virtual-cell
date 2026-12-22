import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from competitive_count_risk import forecasts, calibrate


def test_uncertainty_increases_with_disagreement_without_changing_point_forecast():
    grid = np.array(
        [[0.0, 0.0, 0.0, 0.0], [-1.0, -1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    )
    bank = calibrate(grid, np.array([-0.2, -0.8, 0.2, 0.2]))
    point, low, high, probability = forecasts(grid, bank, True)
    assert np.allclose(point, 0) and high[1] - low[1] > high[0] - low[0]
    assert np.all((probability >= 0) & (probability <= 1))


def test_below_threshold_counts_as_decline():
    x = np.zeros((4, 4))
    bank = calibrate(x, np.array([-1.0, -0.6, 0.1, 0.2]))
    assert np.allclose(forecasts(x, bank, False)[-1], 0.5)


def test_calibrating_lines_never_include_any_record_of_the_held_line():
    from competitive_count_risk_local import other_lines

    rows = [
        {'line': 'A', 'plate': 'P', 'id': 1},
        {'line': 'B', 'plate': 'P', 'id': 2},
        {'line': 'A', 'plate': 'Q', 'id': 3},
    ]
    assert [r['id'] for r in other_lines(rows, 'A')] == [2]
