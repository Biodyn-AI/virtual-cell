from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fit_flat_rna_precursor import synthesis_log2, joint_gate
from fit_flat_rna_transient import Endpoint, conditional_gains


def test_synthesis_fold_uses_changes_in_active_promoter_and_both_driver_levels():
    ag = np.array([3.,6.,3.]); slow = np.array([2.,3.,2.]); fast = np.array([4.,6.,3.])
    terms = synthesis_log2(ag,slow,fast,0.,0.)
    assert terms == pytest.approx([0,1,0])
    assert synthesis_log2(ag,slow,fast,1.,-1.) == pytest.approx([0,1,1/np.log(2)])
    with pytest.raises(ValueError):
        synthesis_log2([0,1], [0,1], [0,2],1.,1.)


def test_joint_fit_retains_late_anchor_and_gate_checks_mature_error_independently():
    late = Endpoint(0.,np.ones(1),np.ones(1),np.zeros(1)),1.
    early = [(Endpoint(0.,np.ones(1),np.zeros(1),np.ones(1)),1.)]*3
    b,c = conditional_gains(.5,late,[.1]*3,early,additional_residual=lambda b,c: [c/np.log(2)-1.]*3)
    assert b/np.log(2) == pytest.approx(.5)
    assert .5 < c/np.log(2) < .55
    assert joint_gate(.2,.169,.30,.304)
    assert not joint_gate(.2,.169,.30,.306)
    assert not joint_gate(.2,.181,.30,.301)
