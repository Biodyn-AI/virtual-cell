"""Study 735 roster, endpoint alignment and interval checks, synthetic only."""
from itertools import combinations
import numpy as np
import pytest

from scripts import systems_protein_history_score as score


def test_names_and_independent_enumeration():
    names = [f"old{j}" for j in range(209)] + ["713."+k for k in score.old.TRANSIT] + [
        f"714.{j}" for j in range(17)] + [f"715.{j}" for j in range(22)]
    names += ["724."+k for k in score.clock.LABELS]
    names += ["734."+k for k in score.fresh.LABELS]
    roster = score.field(names)
    assert len(set(roster["names"]))==145860 and roster["nominee"]==281
    expected = [(i,i,1.) for i in range(312)]+[(i,j,p) for i,j in combinations(range(312),2)
                                                for p in (.25,.50,.75)]
    np.testing.assert_array_equal(roster["spec"],expected)
    groups = roster["groups"]
    assert len(groups)==16 and len(groups["field"])==144926 and len(groups["legacy"])==118301
    assert len(groups["controls"])==145 and len(groups["own_pairs"])==933
    assert sorted(groups["pairs"]+groups["singles"])==groups["field"]
    assert sorted(groups["cross"]+groups["legacy"]+groups["added"])==groups["field"]
    assert all(281 not in expected[k][:2] for k in groups["field"])
    assert len(set(map(tuple,roster["effects"])))==41
    with pytest.raises(ValueError):
        score.field(names[::-1])


def test_historical_alignment():
    x = dict(genes=np.array(["A","B"]),minutes=np.array([1440]),chromosome=np.array([1,2]),
             valid=np.array([True,False]))
    update = dict(**x,names=np.array(score.fresh.LABELS),predictions=np.zeros((31,2)))
    score.check(x,update)
    for wrong in [dict(genes=x["genes"][::-1]),dict(minutes=[1]),dict(covered=x["valid"]),
                  dict(valid=~x["valid"]),dict(predictions=update["predictions"]+.1)]:
        with pytest.raises(ValueError):
            score.check(x,update|wrong)


def test_ratio_and_interval_on_two_chromosomes():
    panel = score.old.points(np.array([1.,2.,4.]),np.array([[.4,.8,1.],[.2,1.2,3.8]]),
                             np.array([1,2,2]),[(0,0,1.),(1,1,1.)])
    row = score.clock.contrasts(panel,[[0,1]],128)[0]
    np.testing.assert_allclose(row["omissions"],[-1.6,.2])
    assert row["gain"]==pytest.approx(-1.)
    assert row["lower_97_5"]==pytest.approx(-1.6)
    assert row["upper_97_5"]==pytest.approx(.2)
