import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_separate_dose_shape_from_untreated_range():
    from replay_starved_akt_independent_egf import raw_fold_audit
    r=raw_fold_audit([[1.,2.,3.],[1.,4.,6.]],[[2.,4.,6.],[2.,8.,24.]],[0.,10.],[0,5,10])
    assert r['observed']['10.0']==[1.,2.,2.]
    assert r['predicted']['10.0']==[1.,2.,4.]
    assert r['mean_absolute_log2_error']==pytest.approx(.5)
