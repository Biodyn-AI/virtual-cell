import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_matrix_viability_rescue import braid_response, rescue


def test_reparameterization_uses_the_same_published_braid_equation():
    pytest.importorskip("synergy")
    from synergy.combination import BRAID

    raw = np.array(
        [1.0, -0.1, 0.3, 0.7, np.log(0.9), np.log(1.7), np.log(0.8), np.log(1.5), -0.7]
    )
    a, b = np.meshgrid([0, 0.25, 1, 7], [0, 0.4, 1, 2])
    expected = BRAID(
        E0=1, E1=0.67, E2=0.23, E3=-0.1, h1=0.9, h2=1.7, C1=0.8, C2=1.5, kappa=-0.7
    ).E(a, b)
    np.testing.assert_allclose(braid_response(BRAID(), a, b, raw), expected)


def test_all_original_finite_predictions_stay_fixed():
    initial = np.array([40.0, 19.0, 21.0, 21.0])
    actual, notes = rescue(np.ones(20), initial)
    np.testing.assert_array_equal(actual, initial)
    assert notes == ["retained"] * 3
