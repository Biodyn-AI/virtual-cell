import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_score import grouped_error, strongest


def test_repeated_accessions_and_missing_dishes():
    pred = np.array([[0.2, 0.3], [0.4, 0.4], [0.6, 0.7]])
    obs = np.array([[0.2, 0.4], [0.4, 0.4], [np.nan, 0.5]])
    err = grouped_error(pred, obs, np.array([0, 0, 1]), np.array([2, 0]))
    np.testing.assert_allclose(err[0], [0, 0.05])
    assert np.isnan(err[1]).all()
    err = grouped_error(pred, obs, np.array([0, 0, 1]), np.array([1, 1]))
    np.testing.assert_allclose(err, [[0.05, 0], [0.1, 0.2]], atol=1e-10)


def test_selects_strongest_rival_anew_for_each_draw():
    draws = np.array([[0.2, 0.3, 0.1], [0.5, 0.4, 0.6]])
    np.testing.assert_allclose(strongest(draws, 1), [-0.2, 0.1])
