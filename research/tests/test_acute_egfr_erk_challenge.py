import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_acute_egfr_erk import half_crossing, response_scale


def test_reference_is_pre_egf_stock_and_intervention_stock_is_one():
    assert response_scale([6,4,2],2)==pytest.approx([1,.5,0])
    assert response_scale([2,3,2],2) is None


def test_half_time_is_first_descending_crossing():
    assert half_crossing([0,5,10,20],[1,.6,.4,.8])==pytest.approx(7.5)
    assert half_crossing([0,5,10],[1,.8,.6]) is None
    with pytest.raises(ValueError):
        half_crossing([0,5,5],[1,.9,.2])
