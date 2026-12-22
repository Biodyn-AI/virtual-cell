from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_growth_curve_has_real_dose_units_and_two_measured_endpoints():
    from predict_growth_dose import predict
    at_low = predict(ROOT / "results", 0, 20000, 4, 83)
    at_high = predict(ROOT / "results", 20000, 20000, 4, 83)
    assert at_low["native_RB_percent"] == pytest.approx(4)
    assert at_high["native_RB_percent"] == pytest.approx(83)
    assert predict(ROOT / "results", 100, 20000, 4, 83)["native_RB_percent"] == pytest.approx(46.89, abs=.2)
    with pytest.raises(ValueError):
        predict(ROOT / "results", 21000, 20000, 4, 83)
