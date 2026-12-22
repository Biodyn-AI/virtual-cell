import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_myc_human_rna_transfer import fold


def test_independent_denominators_match_the_observation_reference():
    study={'minutes':[0,60,120],'amount_nM':{'EGF':{'cMyc':[5,10,15]},'PBS':{'cMyc':[5,8,10]}}}
    assert fold(study,'cMyc',[60,120],True)==[1.25,1.5]
    assert fold(study,'cMyc',[60,120],False)==[2.,3.]
    with pytest.raises(ValueError):
        fold(study,'cMyc',[90],True)
