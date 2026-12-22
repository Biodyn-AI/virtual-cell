from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_egfr_inhibition_rnaseq import ratio_forecast, resolved_rows


def test_same_clock_growth_drift_is_removed_in_log_space():
    assert ratio_forecast(.4,-.1,True)==pytest.approx(.5)
    assert ratio_forecast(.4,-.1,False)==pytest.approx(.4)


def test_duplicate_symbols_and_unavailable_pvalues_are_excluded():
    rows=[('A',1.,.9,None),('B',-1.,.2,.5),('oldB',-.5,.2,.5),('C',2.,None,None)]
    matches={'A':{'A'},'B':{'B'},'oldB':{'B'},'C':{'C'}}
    assert set(resolved_rows(rows,matches,False))=={'A'}
    assert resolved_rows(rows,matches,True)=={}
