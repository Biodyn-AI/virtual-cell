from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_ccne2_medium_release import contrasts


def test_time_matched_inhibition_and_own_zero_references():
    # Three distinct harvests from each of two cultures.
    groups={('None',0):[(1,0),(2,3)],('DMSO',9):[(1,1),(2,4)],('Palbociclib',9):[(1,2),(2,5)]}
    by_arm=contrasts([10,20,10,20,40,20],[1.,1.,1.,2.,2.,2.],groups)
    assert by_arm['release'][9]['pooled']==pytest.approx(1.)
    assert by_arm['inhibition'][9]['pooled']==pytest.approx(-1.)
    assert by_arm['inhibition'][9]['replicates']=={1:-1.,2:-1.}
    assert by_arm['inhibition'][9]['eligible']


def test_low_counts_only_exclude_comparison_using_that_library():
    groups={('None',0):[(1,0)],('DMSO',9):[(1,1)],('Palbociclib',9):[(1,2)]}
    by_arm=contrasts([3,20,10],[1.,1.,1.],groups)
    assert not by_arm['release'][9]['eligible']
    assert by_arm['inhibition'][9]['eligible']
