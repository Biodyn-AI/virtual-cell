import numpy as np
import pytest

from repeat_drug_serial_evaluation import score_serial_curves


def test_each_cell_is_equally_weighted_after_averaging_its_doses():
    curves=np.repeat([10,11,12],3)
    y=np.zeros(9)
    first=np.array([0,1,2,3,4,5,6,7,8])
    cells=np.repeat(["a","a","b"],3)
    drugs=np.repeat(["q","r","q"],3)
    dates=np.repeat(["1","2","2"],3)
    scores=score_serial_curves(y,np.stack([first,first+2],axis=1),["candidate","other"],
                             "candidate",curves,cells,drugs,dates,draws=64)
    assert scores["methods"]["candidate"]["mae"] == pytest.approx((2.5+7)/2)
    assert scores["strongest"]["crossed_95"] == pytest.approx([2,2])
    assert len(scores["leave_date_out"])==2


def test_partial_curves_cannot_enter_the_primary_score():
    with pytest.raises(ValueError):
        score_serial_curves([1,1],np.ones((2,2)),["a","b"],"a",[1,1],
                            ["c","c"],["d","d"],["t","t"],draws=2)
