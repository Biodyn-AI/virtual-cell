from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_myc_erk_synthesis import multiplier,implied_fraction


def test_floor_pivot_and_two_arm_calibration_are_consistent():
    assert multiplier(0.,12.,.6)==pytest.approx(.4)
    assert multiplier(12.,12.,.6)==pytest.approx(1.)
    reference=13.
    observed=multiplier(1.8,12.,.65)/multiplier(reference,12.,.65)
    assert implied_fraction(observed,1.8,reference,12.)==pytest.approx(.65)
    assert implied_fraction(2.,1.8,reference,12.)==0.
    assert implied_fraction(.01,1.8,reference,12.)==1.
    with pytest.raises(ValueError):
        implied_fraction(.5,4.,4.,12.)
