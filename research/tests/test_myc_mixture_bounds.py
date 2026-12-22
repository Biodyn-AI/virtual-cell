from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from review_myc_transcript_mixture import ratios,shared_weights


def test_two_individually_plausible_outcomes_can_require_incompatible_weights():
    a={'X':{'PBS':1.,'EGF':.5},'Y':{'PBS':1.,'EGF':2.}}
    stats=ratios(a,1.5)
    assert stats['in_bounds'] and stats['range']==[.5,2.]
    assert shared_weights([a,a],[.8,1.5])['feasible'] is False
    yes=shared_weights([a,a],[.8,.8])
    assert yes['feasible'] and sum(yes['weights'].values())==pytest.approx(1.)
    assert ratios(a,.4)['in_bounds'] is False


def test_positive_control_support_is_required():
    with pytest.raises(ValueError):
        ratios({'X':{'PBS':0.,'EGF':1.}},1.)
