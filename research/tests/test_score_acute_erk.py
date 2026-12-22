from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_acute_egfr_erk import score_curve


def test_irregular_minutes_and_own_drug_reference():
    measured={'minutes_after_drug':[0,.025,.05],'ordinate':[.8,.5,.2]}
    summary=score_curve([0,1,2,3],[11,9,7,3],3,measured)
    assert summary['pre_EGF_subtracted']==pytest.approx([1,.625,0])
    assert summary['measured_drug_start_fold']==pytest.approx([1,.625,.25])
    assert summary['induced_mae_drug_start_normalized']==pytest.approx(.125)
    assert summary['induced_mae_printed_ordinate']==pytest.approx((.125+.2)/2)


def test_out_of_coverage_clock_blocks_nearest_endpoint_extrapolation():
    with pytest.raises(ValueError):
        score_curve([0,1],[5,3],2,{'minutes_after_drug':[0,1],'ordinate':[1,.5]})
