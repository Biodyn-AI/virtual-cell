from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_forecast_uses_the_same_donor_weights_for_rna_and_kinetic_curves():
    from predict_reentry_rna import forecast

    methods = {k: [[2., 4.]] for k in ("Fan", "Waters", "Chang", "weighted_kinetic")}
    lock = {"genes": ["R"], "gu": {"Serum": {"hours": [1., 2.], "methods": methods}}}
    got = forecast(lock, "Serum", "R", [1.5], .5)
    np.testing.assert_allclose(got["kinetic_log2"], [1.5])
    np.testing.assert_allclose(got["empirical_log2"], [1.5])
    with pytest.raises(ValueError, match="outside"):
        forecast(lock, "Serum", "R", [3.], .5)
