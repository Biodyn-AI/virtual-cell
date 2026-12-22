import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from pancrispr_paired_library_score import interaction,signs


def test_library_interaction_is_paired_and_sensitive_to_direction():
    loss=np.array([[[1.,2.,3.],[2.,4.,6.]],[[3.,4.,5.],[3.,5.,7.]]])
    _,gain=interaction(loss,1,0)
    np.testing.assert_array_equal(gain,[1.,1.,1.])
    assert signs(gain)['two_sided']==.25
    assert signs(-gain)['two_sided']==.25
