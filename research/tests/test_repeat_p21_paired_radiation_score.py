import numpy as np
import pytest
from repeat_p21_paired_radiation_score import public_terminal, summarize


def test_original_functionals_must_be_sixth_actual_step():
    q=np.array([.1,.5,.9]);full=np.arange(36.,dtype=np.float32).reshape(2,3,6);terminal=full[:,:,-1];bank=dict(quantiles=q,full_quantiles=full,step6_quantiles=terminal,names=np.array(['median','central_mean']),ids=np.array(['x','y']),values=np.column_stack([terminal[:,1],terminal.mean(axis=1)]));public_terminal(bank,bank['ids'],allow_small=True)
    bank['step6_quantiles']=full[:,:,2]
    with pytest.raises(ValueError):public_terminal(bank,bank['ids'],allow_small=True)


def test_nominee_must_beat_every_eligible_rival_in_each_draw():
    error=np.array([[1.,2.,.5],[1.,2.,.5],[1.,2.,.5]]);v=summarize(error,error,['blend_driven','x','y'],{},repeats=32)
    assert v['rank']==2 and v['strongest']=='y';assert v['reselected_gain_95']==[-.5,-.5]
