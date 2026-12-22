from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_protein_robust import robust_site, historical_mixture


def test_replicate_disagreement_reduces_influence_of_one_noisy_calibrant():
    x = np.arange(12, dtype=float)[:, None, None] * np.ones((1, 5, 1))
    y = 2 + x[:, :, 0]
    noisy = y.copy()
    noisy[-1] += 25
    weights = np.ones_like(y)
    weights[-1] = 0.02
    h = np.tile([[[3.0]]], (1, 5, 1))
    a = robust_site(x, noisy, h, np.ones((5, 1)), 4, 0.6, np.ones_like(y))
    b = robust_site(x, noisy, h, np.ones((5, 1)), 4, 0.6, weights)
    assert np.abs(b - 5).mean() < np.abs(a - 5).mean()


def test_training_mixture_handles_equal_and_missing_features():
    site = {
        "p": np.array([[0.2, np.nan], [0.4, 0.4]]),
        "q": np.array([[0.4, np.nan], [0.5, 0.1]]),
    }
    fits, _, _ = historical_mixture(
        [(site, np.array([0, 2])), (site, np.array([0, 2]))], ["p", "q"]
    )
    assert np.allclose(fits.sum(0), 1) and np.isfinite(fits).all()
