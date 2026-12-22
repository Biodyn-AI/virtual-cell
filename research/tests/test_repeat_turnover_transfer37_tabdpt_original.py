import numpy as np
from repeat_turnover_transfer37_tabdpt_original import compare


def test_cambridge_parity_requires_both_mean_and_maximum_per_functional():
    original=np.zeros((256,2));modified=original.copy();modified[:,0]=3e-6
    assert not compare(modified,original)['passed']
    modified=original.copy();modified[0,1]=3e-5
    assert not compare(modified,original)['passed']
    assert compare(original,original)['passed']
