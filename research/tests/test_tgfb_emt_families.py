from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_shared_protein_limits_use_within_replicate_extrema_before_averaging():
    from score_tgfb_emt_families import family_bounds, outside
    rows={'a':[0.,3.,.5],'b':[2.,1.,1.5]}
    interval=family_bounds(rows)
    assert interval['average_bounds']==pytest.approx([.5,6.5/3])
    assert outside(1.,interval['average_bounds'])==0.
    assert outside(-.5,interval['average_bounds'])==pytest.approx(1.)
