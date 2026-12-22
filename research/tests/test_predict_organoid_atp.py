import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from predict_organoid_atp import predict_future, predict_combination


def test_day_three_prospectively_sealed_case_and_domain():
    p = predict_future("gefitinib", 0.6122405740329203)
    assert p["day6"] == pytest.approx(0.489, abs=0.001)
    assert p["day9"] == pytest.approx(0.503, abs=0.001)
    with pytest.raises(ValueError):
        predict_future("oxaliplatin", 0.4)
    with pytest.raises(ValueError):
        predict_future("afatinib", float("nan"))


def test_simultaneous_estimates_preserve_above_vehicle_signal():
    assert predict_combination(1.2, 0.9) == pytest.approx(
        {"bliss": 1.08, "highest_single_agent": 0.9}
    )
    assert predict_combination(0, 0.8) == {"bliss": 0, "highest_single_agent": 0}
