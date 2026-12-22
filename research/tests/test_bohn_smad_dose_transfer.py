from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_state_curve_uses_the_dose_specific_receptor_shape_and_handles_zero_baseline():
    from challenge_bohn_smad_doses import transfer

    result = transfer(np.array([0., .3, 2., .1]), np.array([0., .6, 1., .2]), np.array([0., .4, .2, .12]))
    assert result == pytest.approx([0., .2, .2, .06])
