from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_lincs_erk_sentinels import direction_summary


def test_recovery_requires_early_decrease_and_is_distinct_from_complete_return():
    folds={(3,.04):-2.,(24,.04):-.5,(3,.12):.3,(24,.12):.8,(3,.37):-.4,(24,.37):-.7}
    s=direction_summary(folds,[.04,.12,.37])
    assert s['early_suppressed']==2 and s['suppressed_then_recover']==1
    assert s['positive_late_minus_early']==2 and s['crosses_vehicle']==0
    assert s['median_late_minus_early']==.5
