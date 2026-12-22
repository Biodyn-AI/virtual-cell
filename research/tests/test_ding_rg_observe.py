import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from ding_rg_observe import contrasts, guide_targets


def test_multiple_guides_same_target_and_exact_controls():
    assert guide_targets("DEAF1_g1,DEAF1_g3") == {"DEAF1"}
    assert guide_targets("Non-Targeting_g2,Non-Targeting_g3") == {"non-targeting"}
    assert guide_targets("Non-Targeting_g2,DEAF1_g3") == {"non-targeting", "DEAF1"}


def test_log_before_group_mean_and_compare_local_controls_only():
    # Four cells across two donors, each with one treated and one control.
    j = np.array([0,1,0,0,1,0,1]); x = np.array([1,1,2,1,1,3,1])
    ptr = np.array([0,2,3,5,7])
    values, treated, ctrl = contrasts(ptr,j,x,["a","a","b","b"],["T","non-targeting","T","non-targeting"],
                                      ["a","b"],["T"],2,[4,2,2,4])
    np.testing.assert_allclose(values[0,0],[np.log1p(53912/4)-np.log1p(53912),np.log1p(53912/4)])
    assert values[1,0,1] > 0
    assert treated.tolist() == [[1],[1]] and ctrl.tolist() == [1,1]
    with pytest.raises(ValueError):
        contrasts(ptr,j,x+.2,["a"]*4,["T"]*4,["a"],["T"],2,[4,2,2,4])
