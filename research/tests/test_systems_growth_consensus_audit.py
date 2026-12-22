"""Cross-check replay implementation on artificial values and altered coefficients."""
import numpy as np
import pytest
from test_systems_growth_consensus import example
from test_systems_growth_edges import labels
from scripts import systems_growth_consensus as m
from scripts import systems_growth_consensus_score as score
from scripts import systems_growth_consensus_verify as v


def test_replay_honors_every_purge_and_feature_cross():
    df = example()
    for k,(train,test) in enumerate(m.split(df)):
        a,b = v.indices(df,k)
        np.testing.assert_array_equal(a,train)
        np.testing.assert_array_equal(b,test)
    rng = np.random.default_rng(974)
    x = rng.uniform(-20,150,(100,88))
    singles = np.sort(rng.uniform(-20,150,(100,2)),axis=1)
    ctx = rng.normal(0.,5.,size=(100,8))
    pred = rng.uniform(0,125,(100,3))
    np.testing.assert_allclose(v.features(x[:,84],singles,ctx,pred),
                               m.design(x,singles,ctx,pred),rtol=0.,atol=1.e-12)


def test_solve_convex_again():
    rng = np.random.default_rng(910)
    n = 120
    z = rng.normal(size=(n,34))
    errors = rng.normal(size=(n,4))
    weights = m.balance(example())
    site = np.arange(n)>=60
    beta = np.zeros_like(m.INCLUDE,dtype=float)
    for j,k in enumerate(m.INCLUDE):
        beta[j,k] = m.solve(z[:,k],errors,weights,site,j!=0)
    record = v.stationarity(z,errors,beta,weights,site)
    assert record['max_gradient']<1.e-7 and record['maximum_refit_gap']<2.e-6
    beta[-1,0] += .01
    with pytest.raises(AssertionError):
        v.stationarity(z,errors,beta,weights,site)


def test_replay_network():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(45,8))
    train = np.arange(20)
    val = np.arange(20,45)
    y = rng.normal(size=20)
    w = np.full(20,.05)
    a = m.network(x[train],x[val],y,w,1,steps=(2,4,6))
    b = v.fit(x[train],x[val],y,w,1,steps=(2,4,6))
    np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-10)


def test_replay_field():
    names=labels()+m.NAMES
    original,ix,groups = score.field(names)
    labels2,members,allowed = v.field(names)
    assert labels2==original and list(groups)==v.KEYS
    np.testing.assert_array_equal(ix,[(min(row),max(row)) for row in members])
    for one,two in zip(groups.values(),allowed,strict=True):
        np.testing.assert_array_equal(np.sort(one),np.sort(two))


def test_replay_linked_components_and_field():
    from scripts import systems_growth_consensus_linked as linked
    from scripts import systems_growth_consensus_linked_score as scoring
    x = example()
    x.loc[60:63,'plate'] = 1
    folds = v.linked_folds(x)
    for k,(fit,test) in enumerate(linked.components(x)):
        np.testing.assert_array_equal(np.flatnonzero(folds==k),test)
        np.testing.assert_array_equal(np.flatnonzero(folds!=k),fit)
    labels_all = labels()+m.NAMES+linked.NAMES
    names,ix,roster = scoring.field(labels_all)
    names2,entries,groups = v.expanded(labels_all)
    assert names==names2 and list(roster)==v.LINKED_KEYS
    np.testing.assert_array_equal(ix,[(min(row),max(row)) for row in entries])
    for one,two in zip(roster.values(),groups,strict=True):
        np.testing.assert_array_equal(np.sort(one),np.sort(two))


def test_absolute_contrasts_share_a_common_denominator():
    # 2 omissions, 4 short draws, 6 fixed draws. A gain compares old minus linked.
    a = np.arange(7,dtype=float)
    b = 2*a
    record = v.compare(np.column_stack([a,b]),np.column_stack([a[1:],b[1:]]),3,0,1)
    assert record['gain']==0 and record['omissions_positive']==2
    assert record['interval97_5']==np.percentile(a[1:],[1.25,98.75]).tolist()
