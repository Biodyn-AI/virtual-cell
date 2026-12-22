import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from competitive_fresh_quantile import fresh, transform


def test_held_roster_is_repeatable_and_excludes_every_historical_target():
    pool = list('ABCDEFGH')
    held = fresh(pool, pool, {'B', 'D', 'E'}, 3)
    assert len(set(held)) == 3 and not set(held) & {'B', 'D', 'E'}
    assert fresh(pool[::-1], pool, {'B', 'D', 'E'}, 3) == held


def test_donor_transforms_use_fixed_training_moments():
    source = np.array([[0.0, 2.0], [1.0, 4.0]])
    unit = transform(source, np.array([0.0, 3.0]), np.array([1.0, 2.0]))
    assert np.allclose(unit, np.tanh([[0.0, -0.5], [1.0, 0.5]]))


def test_same_panel_selection_minimizes_absolute_error_and_ignores_excluded_genes():
    from competitive_expanded_liu import matched_validation_mae

    truth = np.array([[1.,2.,300.],[2.,2.,100.]])
    forecast = np.array([[1.,3.,0.],[2.,1.,0.]])
    assert matched_validation_mae(forecast,truth,np.array([True,True,False])) == .5
