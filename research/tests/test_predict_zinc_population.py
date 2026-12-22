from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))


@pytest.mark.parametrize("hour", [24, 48])
@pytest.mark.parametrize("condition,arm", [("minimal", "MM"), ("strong-deficiency", "ZD3")])
def test_forecasts_reproduce_frozen_external_condition_estimates(hour, condition, arm):
    from lineage_clock import load
    from predict_zinc_population import forecast
    records = ROOT/"results"
    forecasts = load(records/"fate_arrest_external_frozen.json.gz")["forecasts"]
    key = f"scramble/{arm}/{hour}"
    anchor = forecasts[key]["persistence"][1]
    predicted = forecast(condition, hour, anchor, 1., records)
    assert predicted["measured_donor_count"] == pytest.approx(forecasts[key]["Lo_measured"][1])
    assert predicted["condition_arrest_count"] == pytest.approx(forecasts[key]["condition_arrest"][1])


def test_cannot_transfer_to_unmeasured_horizon_or_invalid_count():
    from predict_zinc_population import forecast
    for hour, anchor in [(30,1), (48,0), (48,float("nan"))]:
        with pytest.raises(ValueError):
            forecast("strong-deficiency",hour,anchor,None,ROOT/"results")
