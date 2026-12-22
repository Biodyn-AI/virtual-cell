from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from superiority_protein import split_new, historical_anchor, orthogonal_shrink


def test_new_recipients_are_separate_and_reordering_does_not_change_panel():
    names=np.array(['a','b','c','d','e','f'])
    panels=split_new(names)
    assert sorted(panels)==['A']*3+['B']*3
    np.testing.assert_array_equal(split_new(names[::-1]),panels[::-1])


def test_lineage_anchor_excludes_unknown_and_uses_extra_history():
    y=np.array([[0.],[2.],[10.]])
    test=historical_anchor(y,np.array(['a','a','b']),np.array(['a','new']),1)
    np.testing.assert_allclose(test[:,0],[(2+4)/3,4.])


def test_orthogonal_shrink_removes_only_unsupported_output_directions():
    basis=np.array([[1.,0.],[0.,1.],[0.,0.]])
    value=np.array([[2.,3.,5.]])
    np.testing.assert_allclose(orthogonal_shrink(value,basis,np.array([1.,.5])),[[2,1.5,0]])
