from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_historical import marginal, historical_copula


def test_empirical_marginal_is_monotone_with_ties_and_finite_outside_support():
    cal = np.array([[0, 1], [1, 1], [1, 1], [3, 1]], float)
    z = marginal(cal, np.array([[-10, 1], [1, 1], [30, 1]], float))
    assert np.isfinite(z).all() and (np.diff(z[:, 0]) > 0).all()
    np.testing.assert_allclose(z[:, 1], 0)


def test_historical_associations_survive_reversed_laboratory_scales():
    x = np.arange(80, dtype=float)[:, None]
    history = np.concatenate([x, 100 + 2 * x])
    bodies = np.concatenate([2 * x, 19 + 3 * x])
    sites = np.repeat([1, 2], 80)
    target = 3 + x
    response = historical_copula(
        history, bodies, sites, target, -3 + 5 * x, target[10:70]
    )
    assert np.corrcoef(response.ravel(), x[10:70].ravel())[0, 1] > 0.99
