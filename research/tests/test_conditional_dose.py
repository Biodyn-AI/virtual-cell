from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_three_measured_doses_recover_a_saturating_curve_on_a_new_dose():
    from conditional_dose import predict
    doses = np.array([0., 2., 5., 20.])
    response = 4 + 61 * doses / (doses + 3.)
    pred = predict([2., 5.], 2, 5, 20, *response[[0,2,3]])
    np.testing.assert_allclose(pred["curves"]["Hill"], response[[1,2]], rtol=1.e-8)
    assert pred["ec50"] == pytest.approx(3.)


def test_unattainable_anchor_is_flagged_and_finite():
    from conditional_dose import predict
    p = predict([0, 4, 80], 1, 4, 80, 10, 7, 90)
    assert p["boundary"] == "power_law_limit"
    assert np.isfinite(p["curves"]["Hill"]).all()
