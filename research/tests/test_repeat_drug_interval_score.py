import numpy as np
import pytest
from repeat_drug_interval_score import score_site


def test_equal_family_weight_retains_duplicate_competitor_and_exact_range():
    y=np.zeros(4);q=np.zeros((4,3,5));q[:,1]=np.array([.1,.5,.5,.5])[:,None]
    info=score_site(y,q,["ours","alternate","alias"],"ours",["a","b","b","b"],["x","y","z","w"],draws=32)
    assert info["methods"]["alternate"]["wis"]==pytest.approx(.3)
    assert info["methods"]["alternate"]["median_mae"]==pytest.approx(.3)
    assert info["methods"]["alias"]["family_lower"]==0
    assert info["reselected"]["observed_gain"]==0
    assert info["reselected"]["crossed_95"]==[0,0]
    assert info["methods"]["ours"]["coverage90"]==1
    assert info["methods"]["ours"]["width50"]==0
