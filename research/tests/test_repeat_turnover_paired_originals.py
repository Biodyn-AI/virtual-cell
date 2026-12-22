import numpy as np
import pytest
from repeat_turnover_paired_originals import paired_ids


def test_only_paired_calibration_genes_enter_training():
    ids=np.array(['a','b','c','d'])
    role=np.array([True,False,True,False])
    late=np.array([[.4,.2],[np.nan,np.nan],[np.nan,.5],[np.nan,np.nan]])
    train,query=paired_ids(ids,role,late)
    assert train.tolist()==['a'] and query.tolist()==['b','d']
    late[1,1]=.1
    with pytest.raises(ValueError):paired_ids(ids,role,late)
