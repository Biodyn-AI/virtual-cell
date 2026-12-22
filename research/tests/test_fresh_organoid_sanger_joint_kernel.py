import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_sanger_joint_kernel import source_contrasts


def test_factorial_comparisons_select_the_matching_background():
    loss={}
    for i,name in enumerate(('local','augmented','joint','joint_kernel')):
        loss[name+'_pooled']=[3-i*.1,4-i*.2,5-i*.3]
        loss[name+'_quartiles']=np.array(loss[name+'_pooled'])-.1
    out=source_contrasts(loss)
    assert out['kernels_with_forests_quartiles']['strongest']=='joint_quartiles'
    assert out['forests_with_kernels_quartiles']['strongest']=='augmented_quartiles'
    assert out['kernels_with_forests_quartiles']['gain']==pytest.approx(.2)
    assert out['quartile_granularity_with_both']['gain']==pytest.approx(.1)
