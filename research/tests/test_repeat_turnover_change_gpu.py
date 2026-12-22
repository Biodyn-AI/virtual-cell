import numpy as np
import pytest
from repeat_turnover_change_gpu import discrepancy


def test_preregistered_numerical_tolerances_are_checked_per_column():
    x=np.zeros((10,2))
    stats=discrepancy(x,x.copy(),.001,.00005)
    assert stats['maximum']==[0,0]
    with pytest.raises(ValueError):discrepancy(x,x+1e-4,.001,.00005)
    with pytest.raises(ValueError):discrepancy(x,x[:4],.001,.00005)
