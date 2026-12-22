import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fitness_condition_transfer import mixture_weight, condition_forecasts


def test_condition_weight_uses_absolute_error_and_stays_inside_segment():
    start=np.array([0.,1.,2.,3.]);end=start+1
    assert mixture_weight(start,end,start+.25)==pytest.approx(.25)
    assert mixture_weight(start,end,start+9)==1
    assert mixture_weight(start,start,start)==.5


def test_half_residual_transfers_only_half_of_unexplained_reference_change():
    a=np.array([0.,0.,0.]); b=np.array([2.,2.,2.]);target=np.array([1.,1.,2.])
    estimates=condition_forecasts(a,b,target,a+1,b+1,source_lab='broad',library='KY',day=14,conventional=(a,b))
    np.testing.assert_array_equal(estimates['adapt_half'],[2,2,2.5]);np.testing.assert_array_equal(estimates['fitted_mix'],[2,2,2])
