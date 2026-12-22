from contextlib import contextmanager
import pytest
from repeat_p21_probability109_admission import BoundedCalls


def test_bounded_calls_hold_the_real_admission_and_release_on_count_time_and_error():
    events=[];clock=[100.]
    @contextmanager
    def permit():
        events.append('acquire')
        try:yield
        finally:events.append('release')
    guard=BoundedCalls(permit,limit=2,seconds=5,now=lambda:clock[0])
    with guard.call():assert events==['acquire']
    with guard.call():assert events==['acquire']
    assert events==['acquire','release']
    with guard.call():clock[0]+=7
    assert events[-2:]==['acquire','release']
    with pytest.raises(RuntimeError):
        with guard.call():raise RuntimeError('job error')
    assert events==['acquire','release']*3
    with guard.call():pass
    guard.release()
    assert events==['acquire','release']*4


def test_elapsed_interval_before_next_call_reopens_admission():
    clock=[0];log=[]
    @contextmanager
    def permit():
        log.append(1)
        try:yield
        finally:log.append(0)
    guard=BoundedCalls(permit,now=lambda:clock[0])
    with guard.call():pass
    clock[0]=10
    with guard.call():assert log==[1,0,1]
    guard.release()
    assert log==[1,0,1,0]
