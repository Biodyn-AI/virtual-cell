from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from score_matched_multitask_baselines import opposite_medium, signal_scale


def test_transfer_keeps_analyte_identity_and_reproduces_reciprocal_distance():
    measurements = {"control":{"x":.1,"y":.9}, "treated":{"y":.6,"x":.3}}
    report = opposite_medium(measurements,"control","treated",("x","y"))
    assert report["observed"] == [.3,.6]
    assert report["predicted"] == [.1,.9]
    assert report["mae"] == pytest.approx(.25)


def test_signal_ratio_scales_the_effect_against_vehicle():
    assert signal_scale(-.4,.5) == -.2
    with pytest.raises(ValueError):
        signal_scale(1.,float("nan"))
