import numpy as np
import pytest
from scripts import systems_decay_latent as worker


def test_join_reorders_masks_and_disallows_duplicates():
    def block(row):
        return np.asarray(row),np.broadcast_to(np.array(row)[None,:,None],(15,len(row),4))
    items = [block([2]),block([0,5]),block([4]),block([1,3])]
    y = worker.combine(6,items)
    np.testing.assert_equal(y[0,:,1],np.arange(6))
    with pytest.raises(ValueError):
        worker.combine(6,items[:3])
    with pytest.raises(ValueError):
        worker.combine(6,items[:3]+[block([1,1])])
    with pytest.raises(ValueError):
        worker.combine(6,items[:3]+[block([1,6])])


def test_partial_results_fail():
    a = np.zeros((15,1,4))
    blocks = [(np.array([j]),a.copy()) for j in range(4)]
    blocks[2][1][0,0,1] = np.nan
    with pytest.raises(ValueError):
        worker.combine(4,blocks)
