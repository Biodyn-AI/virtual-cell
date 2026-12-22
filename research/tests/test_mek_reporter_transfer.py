import pytest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from freeze_mek_reporter_transfer import assign_residuals


def test_reporter_mapping_interpolates_lowest_concentration_and_holds_high_anchor():
    grid={1.:1.,.5:.5,.1:.1,0.:0.}
    selected=assign_residuals(.5,.1,[.04,.12,10.0],grid)
    assert selected['0.04']['target_reporter_fraction']==pytest.approx(.259176)
    assert selected['0.04']['residual']==.1
    assert selected['0.12']['residual']==selected['10.0']['residual']==.1
