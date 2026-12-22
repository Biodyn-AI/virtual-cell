import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_her2_inhibitor_transfer import paired_probe_contrast


def test_differences_use_same_probe_and_own_baseline_for_both_drugs():
    eg={'A':{'gene':'BAD','detection_p':[0,0,0],'deposited_log2':[9,10,8]},
        'B':{'gene':'BAD','detection_p':[0,.8,0],'deposited_log2':[3,1,9]}}
    her={'A':{'gene':'BAD','detection_p':[0,0,0],'deposited_log2':[11,11.25,10]},
         'B':{'gene':'BAD','detection_p':[0,0,0],'deposited_log2':[6,2,8]}}
    assert paired_probe_contrast(eg,her,['BAD'],.01,3)['BAD']==pytest.approx([0,.75,0])
    assert paired_probe_contrast(eg,{},['BAD'],.01,3)['BAD']==[None]*3


def test_disagreeing_sample_identity_blocks_probe_comparison():
    one={'q':{'gene':'BRAF','deposited_log2':[2,3],'detection_p':[0,0]}}
    other={'q':{'gene':'RAF1','deposited_log2':[3,4],'detection_p':[0,0]}}
    with pytest.raises(ValueError):
        paired_probe_contrast(one,other,['BRAF','RAF1'],.01,2)
