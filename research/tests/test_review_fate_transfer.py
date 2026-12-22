from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_count_uncertainty_interval_includes_intersecting_prediction():
    from review_fate_transfer import count_errors

    estimate = count_errors(np.array([1.01, 2.]), np.ones(2))
    assert estimate["graphical_range"][0] == pytest.approx(np.log2(2/1.02)/2)
    assert estimate["graphical_range"][0] < estimate["mae"] < estimate["graphical_range"][1]
