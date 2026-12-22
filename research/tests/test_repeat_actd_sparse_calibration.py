import numpy as np
import pytest
from repeat_actd_sparse_calibration import early_scale, calibration_rows, fit_adapted_retention


def test_early_scale_recovers_relative_slope_ignoring_library_offset():
    p = np.linspace(-1., 1., 121)
    early = 9+2*.3*p
    assert abs(early_scale(early,p)-.3)<.001
    assert early_scale(early,np.zeros(len(early)))==0.


def test_budget_is_nested_and_never_uses_an_ineligible_gene():
    genes=np.array(['gene'+str(i) for i in range(90)]);eligible=np.arange(90)%3!=0
    small=calibration_rows(genes,eligible,8);large=calibration_rows(genes,eligible,16)
    assert np.all(large[small]) and small.sum()==8 and large.sum()==16 and np.all(eligible[large])
    order=np.arange(89,-1,-1)
    np.testing.assert_array_equal(small[order],calibration_rows(genes[order],eligible[order],8))


def test_unobserved_genes_enter_adaptation_only_through_their_source_prior():
    rank=np.linspace(0,1,80);early=np.sin(5*rank);p=np.cos(4*rank);local=np.arange(80)<16
    y=2*early-1
    baseline=np.array([.7,1.,.3,.1,0.])
    a=fit_adapted_retention(early,p,rank,local,y,baseline,8.)
    y[~local]=1e8
    b=fit_adapted_retention(early,p,rank,local,y,baseline,8.)
    np.testing.assert_array_equal(a,b)
    with pytest.raises(ValueError):
        fit_adapted_retention(early,p,rank,np.zeros(80,bool),y,baseline,8.)
