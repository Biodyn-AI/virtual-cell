import numpy as np
import pytest
from repeat_drug_interval_design import centered_doses, donor_role, score_difference_bounds
from repeat_drug_predictive_width import interval_score


def test_window_has_two_neighbors_on_each_side_with_a_reproducible_even_tie():
    assert centered_doses([3,5,8,1,2,4,6,7,3]) == (2.,3.,4.,5.,6.)
    assert centered_doses([1,2,3,4]) is None
    with pytest.raises(ValueError):
        centered_doses([0,1,2,3,4])


def test_a_shared_donor_receives_one_evaluation_role_across_labs():
    labs={"CTRPv2","GDSC2"}
    roles=[tuple(donor_role("F"+str(i),s,labs) for s in sorted(labs)) for i in range(100)]
    assert set(roles)=={("fit","fit"),("calibration","calibration"),("receiving","omit"),("omit","receiving")}


def test_exact_paired_wis_bounds_include_tails_and_crossing_differences():
    a=np.array([[-.1,.1,.4,.7,1.3],[1,1,1,1,1]])
    b=np.array([[0,.05,.6,.8,1.1],[1,1,1,1,1]])
    lo,hi=score_difference_bounds(a,b)
    for i in range(len(a)):
        y=np.unique(np.r_[a[i],b[i],-100.,100., np.linspace(-1,2,1000)])
        da=interval_score(y,np.tile(a[i],(len(y),1)))
        db=interval_score(y,np.tile(b[i],(len(y),1)))
        assert lo[i]==pytest.approx(min(da-db),abs=1e-13)
        assert hi[i]==pytest.approx(max(da-db),abs=1e-13)
