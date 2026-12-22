from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_dusp6_stock_transfer import assign_free_stock


def test_changes_only_free_protein_and_preserves_bound_erk():
    old=np.array([2.,3.,4.,6.])
    new=assign_free_stock(old,[0,1,2],20,.5)
    assert new==pytest.approx([33,3,4,6])
    assert old==pytest.approx([2,3,4,6])


def test_bound_amount_can_make_a_target_unattainable():
    with pytest.raises(ValueError):
        assign_free_stock(np.array([1.,20.,1.]),[0,1,2],15.,1.)
