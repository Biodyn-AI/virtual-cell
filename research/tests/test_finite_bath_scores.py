from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from score_finite_bath_growth import anchor, donor_curve, donor_half_saturation, interp_doses


def test_readout_preserves_endpoints_and_direction():
    np.testing.assert_allclose(anchor([7, 4, 1], [3, 81]), [3, 42, 81])
    with pytest.raises(ValueError, match="range"):
        anchor([1, 2, 1], [3, 81])


def test_transfer_interpolates_from_vehicle_and_between_positive_doses():
    np.testing.assert_allclose(interp_doses([0, .5, 1, 10, 100], [0, 1, 100], [2, 4, 10]), [2, 3, 4, 7, 10])
    with pytest.raises(ValueError):
        interp_doses([-1], [0, 1], [0, 1])


def test_hill_parameter_is_recovered_without_receiving_counts():
    doses = np.array([0, .1, .3, 1, 3, 10, 20])
    expected = doses / (doses + .6)
    measured = 11 + 80 * expected
    assert donor_half_saturation(doses, measured) == pytest.approx(.6, rel=1e-5)
    np.testing.assert_allclose(donor_curve(doses, measured, doses, fit=False), anchor(measured, [0, 1]))
