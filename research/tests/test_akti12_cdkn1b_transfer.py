from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_carried_acute_drug_and_vehicle_stocks_use_same_native_loss():
    from forecast_akti12_cdkn1b import late_pulse
    from math import log2
    # Native stocks at 3/24 h, plus the extra intact-model stock at the early switch.
    assert late_pulse([2.,2.],[3.,4.],4.,7.,.5)==pytest.approx(log2(6/3))
    assert late_pulse([2.,2.],[3.,4.],4.,7.,0.)==pytest.approx(1.)
