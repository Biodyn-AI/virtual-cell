from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from neural_transfer_v2_h9_score import pooled, select_targets


def test_acquisition_control_conditioning_and_availability():
    mean=np.array([[[2.],[1.]],[[50.],[40.]],[[99.],[0.]]])
    sizes=np.array([[9,10],[1,10],[30,9]])
    x,n,s=pooled(mean,sizes,[0,1,2])
    np.testing.assert_allclose(x,[[1.9]])
    assert n.tolist()==[10] and s.tolist()==[2]
    assert select_targets(n,s,10).tolist()==[False]
