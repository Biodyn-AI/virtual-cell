from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from neural_transfer_v2_predict import forecast


def test_label_alignment_and_novel_pilot_target():
    bank=dict(genes=np.array(['A','B']),targets=np.array(['K']),methods=np.array(['regulated_transfer']),
              predictions=np.array([[[10.,20.]]]),variability=np.array([2.,5.]))
    assert forecast(bank,['K'],['B','A'],None)['predictions'].tolist()==[[20.,10.]]
    pilot=dict(targets=np.array(['new','K']),genes=np.array(['B','A']),
               observed=np.array([[[8.,4.],[4.,2.]],[[8.,4.],[4.,2.]]]),
               groups=np.array(['w1','w2']))
    np.testing.assert_allclose(forecast(bank,['K','new'],['A','B'],pilot)['predictions'],[[2,4],[4,8]])
    with pytest.raises(ValueError,match='two distinct'):
        forecast(bank,['new'],['A'],dict(pilot,groups=np.array(['same','same'])))


def test_multistudy_bank_uses_its_locked_parameters():
    bank=dict(genes=np.array(['A','B']),targets=np.array(['K']),methods=np.array(['historical_multistudy']),
              predictions=np.array([[[4.,5.]]]),variability=np.array([1.,2.]),pilot_parameters=np.array([.25,1.,.5]))
    assert forecast(bank,['K'],['B'],None)['predictions'].tolist()==[[5.]]
    # Only common variation is present, so the historical model scales it by .25.
    pilot=dict(genes=bank['genes'],targets=np.array(['novel','also_novel']),groups=np.array(['w1','w2']),
               observed=np.ones((2,2,2)))
    outcome=forecast(bank,['novel'],['A'],pilot)
    assert outcome['method']=='historical_pilot'
    np.testing.assert_allclose(outcome['predictions'],[[.25]])


def test_prediction_interface_can_use_frozen_cross_gene_parameters():
    bank=dict(genes=np.array(['A','B','C','D']),targets=np.array(['old']),pilot_parameters=np.array([.25,1.,.5]),
              variability=np.array([1,2,3,4]))
    x=np.array([[[0,1,2,4],[2,3,1,0]],[[0,2,2,4],[2,3,1,0]]],float)
    pilot=dict(genes=bank['genes'],targets=np.array(['novel','also_new']),groups=np.array(['1','2']),observed=x)
    params=dict(rank=2,mode_weight=.5,historical_pilot=[.25,1.,.5])
    outcome=forecast(bank,['novel'],['C'],pilot,params)
    assert outcome['method']=='cross_gene_modes' and outcome['predictions'].shape==(1,1)
    with pytest.raises(ValueError,match='pilot'):
        forecast(bank,['old'],['A'],None,params)
