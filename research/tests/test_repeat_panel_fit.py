import numpy as np
import pytest
from scripts.repeat_panel_fit import diagnostics, fold
from scripts.repeat_surface_score import GRID


def test_holdout_banks_require_a_matching_historical_exclusion():
    assert fold('Oxford-123') == 'Oxford'
    assert fold('Cambridge-abc') == 'Cambridge'
    for name in ['Xvir-d', 'NIH-01', 'Oxford', 'Oxford2-q']:
        with pytest.raises(ValueError):
            fold(name)


def test_diagnostics_keep_projection_input_truth_and_each_fixed_pair():
    rng = np.random.default_rng(42)
    y = rng.integers(30, size=(5,7))
    truth = (y[...,None] <= GRID[:-1]).astype('f')
    other = np.ones_like(truth)
    score = diagnostics({'a':truth,'b':other,'c':other}, y)
    assert score['a'] == 0
    assert score['a+b'] == pytest.approx(score['b']/4)
    assert score['b+c'] == pytest.approx(score['c'])
    assert len(score) == 6
