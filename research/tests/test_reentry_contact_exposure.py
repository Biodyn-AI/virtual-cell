import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_medium_replacement_restarts_exposure_clock_and_dilution_scales_per_cell():
    from reentry_contact_exposure import mean_exposure

    depleted = {"0.1": [1., .1, .01, .001], "1.0": [1., .1, .01, .001]}
    assert np.isclose(mean_exposure(.1, 48, 0, 1, depleted), .001)
    assert np.isclose(mean_exposure(.1, 48, 0, 1, depleted, restart=24), .01)
    assert np.isclose(mean_exposure(.1, 24, 20, 2, depleted), .05*10**(-4/24))
    assert mean_exposure(0, 24, 20, 2, depleted) == 0
