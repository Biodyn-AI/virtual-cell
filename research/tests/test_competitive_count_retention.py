import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from competitive_count_retention import changes, choose_fraction


def test_two_pool_forecast_reproduces_eight_hour_change_and_approaches_plateau():
    r = np.array([-0.04, 0.01])
    assert np.allclose(changes(r, -8, 0.25), r * (-8))
    assert np.allclose(changes(r, 1e5, 0.25)[0], np.log2(0.25))
    assert np.allclose(changes(r, 30, 0), r * 30)
    assert np.isclose(changes(r, 30, 0.75)[1], 0.3)


def test_prefix_curvature_recovers_known_persistent_fraction():
    recent = np.array([-0.07])
    history = np.column_stack([changes(recent, -width, 0.5) / (-width) for width in (16, 24)])
    assert np.allclose(choose_fraction(recent, history), [0.5])
