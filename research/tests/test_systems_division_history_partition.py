"""Verify the secondary review decomposition, including unordered ties."""
import numpy as np
import pytest
from scripts.systems_division_events_order import partition
from scripts.systems_division_history_partition import audit


def test_tied_events_and_missing_denominator():
    field = np.repeat([2,4,8],8)
    hour = np.tile(np.repeat([48,50],4),3)
    y = np.zeros(24)
    y[[0,3,7,9,13]] = 1.
    own = np.tile([.9,.8,.8,.8],6)
    other = np.tile([.4,.4,.7,.5],6)
    published = partition(field,hour,y,own,other)
    assert published['capture']['bounds'] is None
    assert audit(field,hour,y,own,other,published)<1.e-12
    published['distribution']['bounds']['975'][0] += .005
    with pytest.raises(AssertionError):
        audit(field,hour,y,own,other,published)
