from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_percentile_history_ignores_reporter_scale_and_preserves_ties():
    from erk_division_transfer import windows
    x = np.array([[1, 3] * 6, [1, 4] * 6, [2, 5] * 6], dtype=float)
    assert np.allclose(windows(x, True), windows(7 * x + np.arange(12), True))
    assert (np.diff(windows(x, True), axis=0) > 0).all()


def test_rpe_censoring_at_start_and_landmark_excludes_past_events():
    from erk_division_transfer import rpe_landmark
    x = np.tile(np.arange(295.), (4, 1))
    events = np.zeros_like(x)
    events[0, 0] = 1
    events[1, 72] = 1
    events[2, 73] = 1
    values, y, ids = rpe_landmark(x, events)
    assert list(ids) == [2, 3]
    assert list(y) == [1, 0]
    x[:, 73:] = 99999.
    assert np.array_equal(values, rpe_landmark(x, events)[0])


def test_higher_activity_cannot_lower_division_score():
    from erk_division_transfer import train_positive, apply_positive
    x = np.random.RandomState(1).uniform(size=(100, 6))
    model = train_positive(x, x[:, 3] > .4)
    assert all(b >= 0 for b in model['weights'])
    assert np.all(apply_positive(x + .2, model) >= apply_positive(x, model))
