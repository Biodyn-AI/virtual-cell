from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from freeze_lincs_drug_dose import dose_fraction


def test_interpolation_recovers_receptor_calibration_and_limits():
    assert dose_fraction(.5,.5,.41)==pytest.approx(.41)
    assert dose_fraction(0,.5,.41)==0
    assert 0<dose_fraction(.05,.5,.41)<.41<dose_fraction(5,.5,.41)<1


def test_invalid_calibration_and_negative_dose_rejected():
    for args in [(-.1,.5,.4),(1,0,.5),(1,.5,1),(1,.5,float('nan'))]:
        with pytest.raises(ValueError):
            dose_fraction(*args)
