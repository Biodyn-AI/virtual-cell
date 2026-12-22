import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_order_selection_borrows_across_genes_and_never_reads_a_test_response():
    from withdrawal_order import select
    loss=np.array([[0., 1.], [0., 1.], [0., 1.], [1., .9]])
    common, separate, regularized=select(loss)
    assert common==0 and separate.tolist()==[0,0,0,1] and regularized.tolist()==[0,0,0,0]
    with pytest.raises(ValueError):
        select(np.array([[np.nan,1.]]))


def test_contiguous_bar_height_ignores_isolated_error_caps():
    from score_withdrawal_order import bar_heights
    mask=np.zeros((30,14),dtype=bool)
    mask[17:25,3:10]=True
    mask[11:13,3:10]=True
    mask[12:17,6]=True
    assert bar_heights(mask,0,14,25,.65)==[8]
