import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rb_vehicle_reference import correct


def test_uniform_detector_gain_cancels_for_all_reference_modes():
    donor = np.array([12., 15., 30., 65., 80.])
    later = donor * 4
    for corrected in correct([-1., 0.], donor, later).values():
        assert corrected == pytest.approx([-1., 0.])


def test_bright_reference_corrects_drop_in_vehicle_median():
    donor = np.array([10., 11., 40., 80., 90.])
    later = np.array([10., 11., 20., 80., 90.])
    adjusted = correct([-1., 0.], donor, later)
    assert adjusted["bright_q90"] == pytest.approx([0., 1.])
    assert adjusted["two_point_q10_q90"] == pytest.approx([0., 1.])
    with pytest.raises(ValueError):
        correct([-1., 0.], donor[::-1], later)
