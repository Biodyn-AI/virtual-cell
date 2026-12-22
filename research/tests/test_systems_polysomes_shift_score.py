import numpy as np
from scripts import systems_polysomes_shift_score as audit


def test_groups_respect_all_prior_pairs_and_two_sides_of_own_pairs():
    spec=[(0,0,1.),(1,1,1.),(2,2,1.),(3,3,1.),(0,2,.75),(1,3,.5),(2,3,.25)]
    groups=audit.competitors(spec,2)
    assert groups["field"]==[1,2,3,5,6]
    assert groups["historical"]==[2,3,6]
    assert groups["own_pairs"]==[4]


def test_balancing_cells_use_support_counts_and_arm_changes():
    # A rare stratum with two supported genes and one unsupported in a single split.
    changes=np.array([[[0.,1.]],[[1.,2.]],[[0.,4.]]])
    grouped=audit.strata(changes,np.array(["a","a","b"]),np.array([[1],[1],[1]]),
                         np.array([0,1,1]))
    np.testing.assert_equal(grouped.sum(0)[1],[[1.,0.,1.],[2.,1.,6.]])
    assert grouped.sum(0)[:,:,0].sum()==3


def test_scalar_interval_and_omissions_are_paired():
    weights=audit.weights(3,64)
    x=np.array([1.,2.,6.])
    avg=(weights@x)/weights.sum(1)
    summary=audit.intervals(avg,3)
    assert np.isclose(summary["point"],3)
    np.testing.assert_allclose(summary["omissions"],[4,3.5,1.5])
    draws=np.random.default_rng(689).integers(3,size=(64,3))
    np.testing.assert_allclose(summary["lower_95"],np.quantile(x[draws].mean(1),.025))


def test_bootstrap_correlation_matches_direct_weighted_resampling():
    x=np.array([[1.,2.],[2.,4.],[1.,0.],[8.,9.]])
    y=x**2
    group=np.array(["1","2","1","2"])
    draws=audit.weights(2,32)
    values=audit.correlation(x,y,group,draws)
    for k,row in enumerate(draws.astype(int)):
        idx=np.repeat(np.arange(len(group)),row[np.unique(group,return_inverse=True)[1]])
        assert np.isclose(values[k],np.corrcoef(x[idx].ravel(),y[idx].ravel())[0,1])
