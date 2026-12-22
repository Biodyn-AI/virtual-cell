import numpy as np
import pytest
from repeat_turnover_gpu_tabdpt import raw_check


def test_control_covers_every_original_head_column():
    a=np.zeros((4,1,2064),dtype=np.float32)
    assert raw_check(a,a)['elements']==8256
    b=a.copy();b[3,0,-1]=.003
    with pytest.raises(ValueError):raw_check(a,b)
    with pytest.raises(ValueError):raw_check(a[:,:,:2048],a[:,:,:2048])
