import numpy as np
import pytest
from repeat_turnover_change_reference import pack_controls


def test_all_eight_ensembles_retain_native_tensor_layout_and_query_order():
    x=np.arange(18,dtype=np.float32).reshape(1,6,3)
    y=x[:, :4,0]
    raw=np.arange(4128,dtype=np.float32).reshape(2,1,2064)
    triples=[(x+i,y.copy(),raw+i) for i in range(8)]
    contexts,logits=pack_controls(triples,2)
    np.testing.assert_array_equal(contexts['case_04_x'],x+4)
    np.testing.assert_array_equal(logits['case_07'],raw+7)
    for invalid in [triples[:-1],[(x,y,raw[:1])]+triples[1:]]:
        with pytest.raises(ValueError):pack_controls(invalid,2)
