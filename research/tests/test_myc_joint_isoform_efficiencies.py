from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_exact_joint_fit_reports_smallest_required_isoform_efficiency_spread():
    from review_myc_joint_isoform_efficiencies import joint_fit
    c = np.ones((2,2))
    e = np.array([[1.,3.],[3.,1.]])
    result = joint_fit(e,c,np.array([2.5,1.5]))
    assert result["exact"]
    assert result["minimum_efficiency_spread"] == pytest.approx(3.)
    assert result["predicted"] == pytest.approx([2.5,1.5])


def test_joint_impossibility_even_if_each_study_can_individually_fit():
    from review_myc_joint_isoform_efficiencies import joint_fit
    c = np.ones((2,2))
    e = np.array([[1.,3.],[1.,3.]])
    result = joint_fit(e,c,np.array([3.,1.]))
    assert not result["exact"]
    assert result["worst_abs_log2"] == pytest.approx(np.log2(3.)/2,abs=2e-6)
    assert result["predicted"] == pytest.approx([np.sqrt(3.)]*2,abs=2e-6)


def test_edge_extremum_can_exceed_both_pure_transcript_ratios():
    from review_myc_joint_isoform_efficiencies import differential_range
    c = np.array([[1.,9.],[9.,1.]])
    e = c*np.array([1.,3.])
    result = differential_range(e,c)
    t = np.linspace(0.,1.,20001)
    candidates = np.vstack([t,1-t])
    folds = (e@candidates)/(c@candidates)
    grid = folds[0]/folds[1]
    assert result["maximum"]["ratio"] == pytest.approx(grid.max(),rel=1e-7)
    assert result["maximum"]["ratio"] > 2.
    assert result["minimum"]["ratio"] == pytest.approx(1.)


def test_minimum_efficiency_spread_when_the_shared_protein_multiplier_is_free():
    from review_myc_joint_isoform_efficiencies import differential_spread
    c = np.ones((2,2))
    e = np.array([[1.,4.],[4.,1.]])
    assert differential_spread(e,c,2.) == pytest.approx(3.5,rel=1e-6)
    assert differential_spread(e,c,1.) == pytest.approx(1.)
