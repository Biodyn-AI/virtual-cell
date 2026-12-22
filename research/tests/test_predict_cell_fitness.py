from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from predict_cell_fitness import aligned

def test_named_query_can_be_reordered_and_rejects_incomplete_axis():
    x=np.array([[4.,2.,7.],[9.,3.,6.]])
    np.testing.assert_array_equal(aligned(x,['b','a','c'],['a','c']), [[2.,7.],[3.,6.]])
    with pytest.raises(ValueError):aligned(x,['b','a','a'],['a','c'])
    with pytest.raises(ValueError):aligned(x,['b','a','c'],['d'])
