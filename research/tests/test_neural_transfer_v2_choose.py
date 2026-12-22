from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from neural_transfer_v2_choose import combine, natural_key


def test_matched_controls_and_count_weighting_before_pooling():
    group=[('b1','d','T','on'),('b1','d','NT','on'),('b1','d','T','off'),
           ('b1','v','T','on'),('b1','v','NT','on'),('b1','v','T','off')]
    size=[12,10,15,4,8,10]
    means=np.array([[8,4],[5,3],[7,3],[4,12],[1,4],[4,4.]])
    contrasts,count=combine(group,np.array(size),means,['b1'],['T'],'NT')
    np.testing.assert_equal(count,[[12]])
    np.testing.assert_allclose(contrasts,[[[3,1]]])
    contrasts,count=combine(group,np.array(size),means,['b1'],['T'],'same_target_off')
    np.testing.assert_equal(count,[[16]])
    np.testing.assert_allclose(contrasts,[[[(12+0)/16,(12+32)/16]]])
    assert sorted(['batch10','batch2'],key=natural_key)==['batch2','batch10']
