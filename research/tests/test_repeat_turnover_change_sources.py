import numpy as np
import pytest
from repeat_turnover_change_sources import capture_calls


def test_preparation_aborts_before_any_outcome_is_written():
    x=np.arange(12.).reshape(4,3);q=x[:2];y=x[:,0]
    def source(public):
        public(x,y,q,'tabicl',None)
        public(x,y-1,q,'tabicl',None)
        raise AssertionError('The canonical writer must never run during preparation')
    calls=capture_calls(source,'tabicl')
    assert len(calls)==2
    np.testing.assert_equal(calls[1][1],y-1)


def test_wrong_or_missing_second_call_fails():
    def bad(public):public(np.ones((4,2)),np.zeros(4),np.zeros((2,2)),'kumo_small',None)
    with pytest.raises(ValueError):capture_calls(bad,'tabicl')
