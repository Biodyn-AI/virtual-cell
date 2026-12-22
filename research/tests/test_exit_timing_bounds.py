import itertools
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_cellwise_sharp_bounds_match_brute_force_and_prevent_duplicate_exit():
    from exit_timing_bounds import sensitivity
    # Each uncertain cell can exit in at most one of its recorded windows.
    ids=["a","a","a","b","b","fixed"]
    p=np.array([.8,.6,.7,.1,.2,.5]);q=np.array([.4,.3,.5,.8,.7,.2])
    weights=np.array([.2,.1,.2,.3,.15,.05])
    fixed=np.array([0,0,0,0,0,1],dtype=bool)
    eligible=np.array([1,0,1,1,1,0],dtype=bool)
    actual=sensitivity(ids,fixed,eligible,weights,p,q)["range"]
    scored=[]
    for i,j in itertools.product((None,0,2),(None,3,4)):
        y=fixed.copy()
        for k in (i,j):
            if k is not None:y[k]=True
        scored.append(np.sum(weights*((q-y)**2-(p-y)**2)))
    assert actual==pytest.approx((min(scored),max(scored)))


def test_contiguous_windows_assign_boundary_only_to_preceding_landmark():
    from exit_timing_bounds import inside_window
    assert inside_window(4.4,10.4)
    assert not inside_window(10.4,10.4)
    assert not inside_window(4.4,None)


def test_minimum_reassignments_counts_cells_and_detects_immutable_sign():
    from exit_timing_bounds import minimum_reassignments
    # The two largest adverse shifts are windows of the same cell.
    options={"a":[-.0008,-.0009],"b":[-.0006,.0002],"c":[.0003]}
    assert minimum_reassignments(.0011,options)==2
    assert minimum_reassignments(-.0004,options)==2
    assert minimum_reassignments(.002,options) is None
    assert minimum_reassignments(0.,options)==0
