import numpy as np
import pytest
from repeat_p53_score import validate_public


def test_native_quantiles_reconstruct_both_outputs_and_exclude_tails():
    probs=np.array([.05,.1,.5,.9,.95])
    step=np.array([[0,1,2,6,9],[9,9,10,12,99]],float)
    expected=np.column_stack([step[:,2],step[:,1:4].mean(axis=1)])
    ids=np.array(["a","b"])
    packet=dict(ids=ids,names=np.array(["median","central_mean"]),values=expected.copy(),quantiles=probs,step3_quantiles=step)
    validate_public(packet,ids)
    packet["values"][0,0]+=1
    with pytest.raises(ValueError):validate_public(packet,ids)
