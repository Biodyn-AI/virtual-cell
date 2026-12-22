from pathlib import Path
import sys

import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_ljp005_transfer import observed_clocks


def test_missing_treatment_is_an_absent_plate_not_an_imputed_zero():
    plates={'A':{'hours':3,'drug':{'1.11':'A:2','.04':'A:3'},'DMSO':['A:1']},
            'B':{'hours':3,'drug':{'1.11':'B:2'},'DMSO':['B:1']}}
    s,c,p=observed_clocks(plates,{'4609':{'A:1':5.,'B:1':9.,'A:2':4.,'B:2':6.,'A:3':3.}}, {'MYC':'4609'})
    assert s['MYC'][3,1.11]==pytest.approx(-2) and c[3,1.11]==2
    assert s['MYC'][3,.04]==pytest.approx(-2) and c[3,.04]==1
