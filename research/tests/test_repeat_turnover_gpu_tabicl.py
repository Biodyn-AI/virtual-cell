import numpy as np
import pytest
from repeat_turnover_gpu_tabicl import compare


def test_original_comparison_fails_on_changed_identifiers_and_large_native_error():
    a=dict(ids=np.array(['a','b']),train_ids=np.array(['x']),names=np.array(['tabicl/mean','tabicl/median']),
           values=np.array([[.15,.17],[.24,.25]],dtype=np.float32))
    assert compare(a,a)['number']==4
    with pytest.raises(AssertionError):compare(a,dict(a,ids=a['ids'][::-1]))
    with pytest.raises(ValueError):compare(a,dict(a,values=a['values']+1e-4))
