import numpy as np
import pytest
from scripts import systems_decay_inference as worker


def test_bad_partition_and_all_columns_withheld():
    mask = np.array([True,False,True,False])
    days = np.arange(16.).reshape(4,4)+1.
    days[mask] = np.nan
    worker.validate(mask,days,np.array(['1','2','1','2']))
    with pytest.raises(ValueError):
        worker.validate(mask,days,np.array(['1','1','2','2']))
    days[0,2] = 4.
    with pytest.raises(ValueError):
        worker.validate(mask,days,np.array(['1','2','1','2']))


def test_held_assembly_fails_on_overlap_or_mismatch():
    orders = [np.array([3,5]),np.array([0]),np.array([1,4]),np.array([2])]
    def trial(selections):
        return worker.combine(6,[(ids,np.broadcast_to(ids[None,:,None],(2,len(ids),4)),
            np.ones((len(ids),4,3))/3) for ids in selections],2)
    y,weights = trial(orders)
    np.testing.assert_equal(y[0,:,0],np.arange(6))
    assert weights.shape==(6,4,3)
    with pytest.raises(ValueError):
        trial(orders[:3])
    with pytest.raises(ValueError):
        trial(orders[:3]+[np.array([0])])
    with pytest.raises(ValueError):
        trial([np.array([3,3])]+orders[1:])
