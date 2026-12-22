"""1008. Compare a separate bit-mask implementation with explicit missing columns."""
import numpy as np
from test_systems_growth_absence_support import direct
from scripts import systems_growth_absence_check as c


def test_binary_masks_match_direct():
    rng = np.random.default_rng(2027)
    mask = rng.random((220,60))>.16
    fold = np.arange(len(mask))%4
    indices = np.flatnonzero(mask.sum(1)>=54)
    query = [(i,np.flatnonzero(~mask[i])[0]) for i in indices if not mask[i].all()]
    assert len(query)>5
    computed = c.distances(mask,fold,query)
    for row,(i,j) in zip(computed,query,strict=True):
        np.testing.assert_allclose(row,direct(mask,fold,i,j),atol=1.e-10)
