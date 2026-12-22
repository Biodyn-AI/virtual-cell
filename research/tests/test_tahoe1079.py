import numpy as np
import pytest
from scripts.tahoe1079 import complete, masked_loss, fold


def test_partial_edges_dropped_and_missing_preserved():
    which, value = complete([0,1,1,1,2], [1,2,1,0,1], [1,np.nan,0,-1,2],3)
    np.testing.assert_array_equal(which,[1])
    np.testing.assert_equal(value,[[-1.,0,np.nan]])
    with pytest.raises(ValueError):
        complete([0,0,0],[0,1,1],[1,1,2],3)


def test_mask_is_not_zero_fill():
    np.testing.assert_allclose(masked_loss(np.array([[np.nan,1.,2.]]),np.array([[22.,0.,0.]])),[2.5])


def test_skip_unsupported_targets():
    train, test=fold(np.array(['a','a','b','b','c']),np.array(['x','y','x','z','x']),'a')
    np.testing.assert_array_equal(train,[2,3,4])
    np.testing.assert_array_equal(test,[0])
