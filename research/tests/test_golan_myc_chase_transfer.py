import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_golan_myc_chase_transfer import kinase_survival


def test_zero_synthesis_chase_with_constant_signal():
    assert kinase_survival([0,20,40],[2,2,2],20,1) == pytest.approx([1,2**-.5,.5])
    assert kinase_survival([0,20,40],[2,2,2],20,0) == pytest.approx([1,.5,.25])


def test_linear_kinase_interpolation_matches_analytic_hazard():
    expected = math.exp(-math.log(2)/20 * 60*math.log(2))
    assert kinase_survival([0,60],[1,2],20,1)[1] == pytest.approx(expected, rel=1e-10)
    assert kinase_survival([0,30,60],[1,1.5,2],20,1)[-1] == pytest.approx(expected, rel=1e-10)


def test_bad_kinase_reading_blocks_condition():
    with pytest.raises(ValueError):
        kinase_survival([0,60],[1,0],20,1)
