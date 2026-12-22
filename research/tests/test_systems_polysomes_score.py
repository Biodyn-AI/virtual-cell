import numpy as np
from scripts import systems_polysomes_score as score
from vhcell.systems_field import build_field


def test_group_dedup_exact_pairs_and_nominee_reconstructions():
    labels=["occupancy","zero","direct","plus1","trees","ridge"]
    names,spec=build_field(labels)
    curves=np.array([[1.,-1.],[0.,0.],[2.,-2.],[.01,.01],[2.,-2.],[2.,2.]])
    groups=score.groups(labels,spec,curves)
    assert len(groups["field"])==35
    reconstructed=names.index("50%:zero+direct")
    assert reconstructed in groups["field"] and reconstructed not in groups["distinct"]
    assert names.index("trees") not in groups["distinct"]
    assert all(0 not in spec[i][:2] for i in groups["field"])
    assert all(0 in spec[i][:2] for i in groups["own_pairs"])


def test_cluster_bootstrap_matches_naive_reselected_absolute_and_relative_gains():
    sums=np.array([[.4,.8,1.],[.6,2.,.1],[2.,1.,.4]])
    counts=np.array([2,4,1])
    groups={"field":[1,2],"distinct":[1,2]}
    names=["occupancy","x","y"]
    n=64
    rows=list(score.summaries(sums,counts,names,groups,n,chunk=1))
    row=next(r for r in rows if r["comparison"]=="field")
    choices=np.random.default_rng(689).integers(3,size=(n,3))
    scores=np.array([sums[c].sum(0)/counts[c].sum() for c in choices])
    rival=np.min(scores[:,1:],axis=1)
    gain=rival-scores[:,0]
    assert np.isclose(row["lower_pct_95"],np.quantile(100*gain/rival,.025))
    assert np.isclose(row["upper_97_5"],np.quantile(gain,.9875))
    assert row["winner"]=="y"
    for j in range(3):
        keep=np.arange(3)!=j
        z=sums[keep].sum(0)/counts[keep].sum()
        assert np.isclose(row["omissions"][j],min(z[1:])-z[0])


def test_preserve_undefined_zero_denominator():
    sums=np.array([[.5,0],[.5,0.]])
    report=list(score.summaries(sums,np.array([1,1]),["occupancy","zero"],{"field":[1]},128))
    assert len(report)==2
    for row in report:
        assert row["gain_pct"] is None and row["upper_pct_95"] is None
        assert row["undefined"]==128


def test_omissions_are_12_individual_arrays_unchanged_normalization():
    levels=np.arange(3*2*3*4,dtype=float).reshape(3,2,3,4)
    ids=np.arange(18).astype(str).reshape(3,2,3)
    y=score.deletions(levels,ids)
    assert len(y)==12 and "drop_12" not in y
    np.testing.assert_allclose(y["drop_0"],levels[0,0,1:].mean(0)-levels[0,0].mean(0))
    np.testing.assert_allclose(y["drop_11"],levels[1,1,:2].mean(0)-levels[1,1].mean(0))
