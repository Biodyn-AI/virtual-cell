from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from calibrate_egfr_target_engagement import receptor_fit


def test_receptor_only_fit_keeps_near_optimal_and_excludes_baseline_from_loss():
    curves={'0':[1.,0.,0.,0.],'0.01':[1.,.2,.2,.2],'0.03':[1.,.22,.22,.22]}
    fit=receptor_fit(curves,[6.,1.2,1.2,1.2])
    assert fit['selected']=='0.01'
    assert fit['near_optimal']==['0.01','0.03']
    assert fit['mae']['0']==pytest.approx(.2)
    with pytest.raises(ValueError):
        receptor_fit(curves,[1.,.3,None,None])
