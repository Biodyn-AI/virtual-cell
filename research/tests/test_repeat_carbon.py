from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_carbon import predictions, rate_map
from repeat_carbon_source import marker_y


def test_identical_cultures_transfer_the_reference_endpoint():
    t = np.array([0, 1, 3, 6, 24])
    ref = np.array([1.0, 0.72, 0.53, 0.42, 0.3])
    bank = predictions(t, ref, ref[:-1])
    assert bank["pool_and_rate"] == pytest.approx(0.3, abs=0.0002)
    assert bank["persistence"] == pytest.approx(0.42)
    with pytest.raises(ValueError):
        predictions(t, ref, ref)


def test_rate_and_capacity_are_separate_and_fractions_bounded():
    r = np.array([0, 0.1, 0.6, 1.0])
    np.testing.assert_allclose(rate_map(r, 0.8, 2), 0.8 * (1 - (1 - r) ** 2))
    t = np.array([0.5, 1, 2, 4, 8])
    q = np.array([0.96, 0.8, 0.6, 0.51, 0.45])
    bank = predictions(t, q, np.array([0.9, 0.65, 0.38, 0.31]))
    assert all(0 <= p <= 1 for p in bank.values())


def test_marker_center_distinguishes_marker_from_fitted_line():
    a = np.full((50, 85, 3), 255, dtype=np.uint8)
    a[25, 6:79] = [230, 15, 12]
    a[32:37, 37:42] = [230, 15, 12]
    a[29:39, 39] = [230, 15, 12]
    assert marker_y(a, 39, 8, 45, "on")[0] == pytest.approx(34, abs=1)
    assert marker_y(a, 69, 8, 45, "on")[0] is None
