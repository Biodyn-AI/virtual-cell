from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_recipient_calibration_anchor import absolute_weight


def test_one_coefficient_minimizes_absolute_held_donor_error_with_missing_genes():
    a=np.ones((4,3));d=np.arange(12,dtype=float).reshape(4,3)-4
    y=a+.3*d
    y[0,2]=np.nan
    assert absolute_weight(y,a,d)==pytest.approx(.3)
    assert absolute_weight(a+4*d,a,d)==1
    assert absolute_weight(a-d,a,d)==0
    assert absolute_weight(y,a,np.zeros_like(d))==0
