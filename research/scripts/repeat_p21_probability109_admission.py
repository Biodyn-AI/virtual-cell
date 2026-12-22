"""Group short native Chronos calls under one existing shared CPU admission."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time


class BoundedCalls:
    def __init__(self,permit,limit=4,seconds=5,now=time.monotonic):
        self.permit=permit
        self.limit=limit
        self.seconds=seconds
        self.now=now
        self.held=None
        self.count=0
        self.total=0
        self.events=[]

    def release(self):
        if self.held is not None:
            duration=self.now()-self.entered
            self.held.__exit__(None,None,None)
            self.events.append(dict(calls=self.count,held_seconds=duration))
            self.held=None

    @contextmanager
    def call(self):
        if self.held is not None and self.now()-self.entered>=self.seconds:self.release()
        if self.held is None:
            self.held=self.permit()
            self.held.__enter__()
            self.entered=self.now()
            self.count=0
        self.count+=1
        self.total+=1
        try:yield
        except BaseException:
            self.release()
            raise
        if self.count>=self.limit or self.now()-self.entered>=self.seconds:self.release()


def run(studies,engine):
    from repeat_p21_probability109_originals import issue
    from repeat_turnover_external_data import digest
    from repeat_turnover_sparse_source import save_json
    post=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot'
    stage=studies/'2026-12-07-repeat-erk-akt-feasibility/p53/p21_probability109'
    sys.path.insert(0,str(post/'f82_original_chronos'))
    from issue_paired import native
    # Keep the original module, weights, dtype, native scalar/quantile calls,
    # repeat checks and 64-cell source packets. Change only CPU admission.
    previous=native.shared_core
    guard=BoundedCalls(previous)
    native.shared_core=guard.call
    try:issue(studies,engine)
    finally:
        guard.release()
        native.shared_core=previous
    if not guard.total or any(e['calls']>guard.limit for e in guard.events):raise ValueError('Invalid native admission accounting')
    save_json(stage/(engine+'_admission.json'),dict(engine=engine,inference_calls=guard.total,
        max_calls_per_lease=guard.limit,time_limit_checked_between_calls_seconds=guard.seconds,leases=guard.events,
        upstream=digest(Path(native.__file__)),wrapper=digest(Path(__file__)),admission='/tmp/vcell-balanced-erk-reference.lock'))


if __name__=='__main__':run(Path(sys.argv[1]).resolve(),sys.argv[2])
