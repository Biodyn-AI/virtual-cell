import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_matrix_viability_parametric import grid, predict


def test_the_grid_excludes_the_target_and_tracks_drug_axes():
    x = np.r_[np.arange(8), [100, 90, 80, 96, 60, 35], [0.2, 0.4, 0.8, 2, 4, 8]]
    a, b, e = grid(x)
    assert len(e) == 15 and not np.any((a == 1) & (b == 1))
    assert e[(a == 1) & (b == 0)] == 0.9 and e[(a == 0) & (b == 1)] == 0.6
    assert e[(a == 2) & (b == 2)] == 0.07


def test_fits_the_hidden_center_of_an_independent_hill_product():
    pytest.importorskip("synergy")
    d = np.array([0.3, 1.0, 3.0])
    s1 = 1 / (1 + d / 0.7)
    s2 = 1 / (1 + d / 1.5)
    y = np.outer(s1, s2)
    x = np.r_[100 * np.delete(y.ravel(), 4), 100 * s1, 100 * s2, d, d]
    p, _ = predict(x)
    assert abs(p[2] - 100 * y[1, 1]) < 1e-3
    assert np.isfinite(p).all()
