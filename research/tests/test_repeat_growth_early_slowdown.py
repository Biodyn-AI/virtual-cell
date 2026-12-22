import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_growth_early_slowdown import choose_decay, trajectory


def test_relaxation_recovers_unseen_increments_at_known_decay():
    q = 0.5
    velocity = 0.1 + 0.4 * q ** np.arange(6)
    x = np.r_[3.0, 3.0 + np.cumsum(velocity[:4])]
    assert trajectory(x[None, :], q, 0.0)[0] == pytest.approx(velocity[4:].sum())
    assert choose_decay(x[None, :]) == pytest.approx(q)


def test_constant_growth_and_measured_count_scale():
    x = np.array([[3.0, 3.1, 3.2, 3.3, 3.4], [2.0, 1.9, 1.8, 1.7, 1.6]])
    assert np.allclose(trajectory(x, 0.5, 1.0), [0.2, -0.2])
    with pytest.raises(ValueError, match="finite"):
        trajectory(np.full((1, 5), np.nan), 0.5, 0.1)
