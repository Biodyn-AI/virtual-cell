from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from score_benary_phase_balance import common_phases, direct_standardization, phases_from_scores


def test_no_support_or_mutually_exclusive_populations_are_reported():
    control=np.array([[120,2,1],[24,2,3]])
    treated=np.array([[20,150,40],[50,160,25]])
    phases,weights=common_phases(control,treated)
    assert phases.tolist()==[0] and weights==pytest.approx([1.])
    phases,weights=common_phases(np.array([[70,20,1],[45,30,1]]),np.array([[33,22,2],[15,10,0]]))
    assert phases.tolist()==[0,1] and weights[0]==pytest.approx((70/90+45/75)/2)


def test_equal_within_phase_stocks_cancel_even_when_marginal_mixes_differ():
    source=np.array([[[[1.,8.]],[[1.,8.]]],[[[5.,3.]],[[5.,3.]]]])
    assert direct_standardization(source,np.array([.25,.75])).tolist()==[[0.],[0.]]
    changed=source.copy()
    changed[:,1]*=.5
    assert direct_standardization(changed,np.array([.25,.75]))==pytest.approx(np.array([[-1.],[-1.]]))


def test_low_and_high_marker_profiles_have_reproducible_assignments():
    assert phases_from_scores(np.array([[-.1,.3,.1],[-.3,.1,.2]])).tolist()==[0,1,2]
