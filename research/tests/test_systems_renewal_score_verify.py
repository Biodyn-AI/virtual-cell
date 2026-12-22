"""Verification on synthetic predictions, direct pairing and corruptions."""
import numpy as np
import pytest

from scripts import systems_renewal_score as score
from scripts import systems_renewal_score_verify as check
from vhcell.systems_field import build_field


def test_independent_reselection_and_corruption():
    labels = ["renewal","base","twin","third"]
    names,spec = build_field(labels)
    groups = score.groups(labels,spec)
    rng = np.random.default_rng(42)
    sizes = np.arange(2,7)
    loss = rng.uniform(.1,2.,(len(sizes),len(names)))
    loss[:,2] = loss[:,1]
    direct = list(score.paired(loss,sizes,names,groups,101,False))
    record = dict(draws=[101],records=direct)
    result = check.intervals(loss,sizes,names,groups,record)
    assert result["maximum_gap"] < 1.e-12
    direct[-2]["lower_pct_95"] += .001
    with pytest.raises(AssertionError):
        check.intervals(loss,sizes,names,groups,record)


def test_dominance_with_ties():
    loss = np.array([[.1,.2,.3,.2,.1],[.5,.4,.5,.4,.5]])
    reduced = check.reduce_contest(loss,[0,1,2,3,4])
    assert len(reduced) == 2
    for fractions in [[0.,1.],[1.,0.],[.5,.5],[1.,1.]]:
        assert np.min(fractions @ loss) == np.min(fractions @ loss[:,reduced])


def test_classification():
    labels = ["renewal","base","twin","third"]
    names,spec = build_field(labels)
    assert check.families(labels,names) == score.groups(labels,spec)


def test_agreement():
    y = np.array([-.8,0.,.9,.2,-.4])
    chrom = np.array(["X","2","X","1","2"])
    x = np.vstack([np.zeros(5), y, y, -1.5*y])
    labels = ["renewal","base","twin","third"]
    names,spec = build_field(labels)
    sums,n,metrics,alias = score.points(y,x,chrom,spec,chunk=2)
    bank = dict(sums=sums,counts=n,alias=alias,**metrics)
    assert check.direct(bank,labels,names,x,y,chrom,list(range(len(names)))) < 1e-12
    bank["sums"][0,0] += .2
    with pytest.raises(AssertionError):
        check.direct(bank,labels,names,x,y,chrom,[0])
