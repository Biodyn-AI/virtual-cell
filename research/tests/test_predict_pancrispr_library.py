import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from predict_pancrispr_library import libraries,shift_available


def test_library_is_explicit_and_input_shift_preserves_missing():
    indices=libraries(['B','A'],['A','B'],2)
    np.testing.assert_equal(indices,[1,0])
    with pytest.raises(ValueError,match='Unknown'):libraries(['C'],['A','B'],1)
    with pytest.raises(ValueError):libraries(['A'],['A','B'],2)
    np.testing.assert_equal(shift_available([[4.,7.]],[[True,False]],[[2.,2.]]),[[2.,7.]])
