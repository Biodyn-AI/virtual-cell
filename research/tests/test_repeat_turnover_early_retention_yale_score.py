import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'scripts'))
from repeat_turnover_early_retention_yale_score import panel


def test_each_line_has_equal_weight_despite_missing_proteins():
    y=np.array([[0.,0.],[0.,np.nan]])
    estimates=np.array([[[0.,0.],[1.,0.]],[[0.,1.],[0.,0.]]])
    out=panel(y,estimates,['nominee','control'],32)
    assert out['line_genes']==[2,1]
    assert out['line_mae']['nominee']==[0.,1.]
    assert out['pooled_mae']['nominee']==.5
    assert out['pooled_mae']['control']==.25
    assert out['gain']==pytest.approx(-.25)
