import numpy as np
import pytest
from repeat_turnover_transfer37_full_contracts import validate_contract


def test_false_same_shape_request_is_rejected_if_issued_targets_or_receiver_identity_changes():
    x = np.arange(15.).reshape(5,3)
    y = np.array([.1,.2,.3,np.nan,np.nan])
    ids = np.array(['a','b','c','d','e'])
    tr, qu = np.array([0,1,2]),np.array([3,4])
    valid = (x[tr],y[tr],x[qu])
    validate_contract(valid,x,y[tr],ids,tr,qu)
    with pytest.raises(AssertionError):
        validate_contract((x[tr],y[tr]+1,x[qu]),x,y[tr],ids,tr,qu)
    with pytest.raises(AssertionError):
        validate_contract((x[tr],y[tr],x[qu][::-1]),x,y[tr],ids,tr,qu)
    with pytest.raises(ValueError):
        validate_contract(valid,x,y[tr],np.array(['a','b','c','a','e']),tr,qu)
