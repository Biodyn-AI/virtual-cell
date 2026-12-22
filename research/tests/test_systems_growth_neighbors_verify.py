"""Study 984. Check reviewer arithmetic independently of scientific records."""
import numpy as np
from test_systems_growth_neighbors import distances
from test_systems_growth_edges import labels
from scripts import systems_growth_neighbors as model
from scripts import systems_growth_neighbors_score as score
from scripts import systems_growth_neighbors_verify as audit


def test_all_distances_from_independent_search_with_missing_lines():
    rng = np.random.default_rng(42)
    panel = rng.normal(70.,40.,size=(56,12,16))
    panel[rng.random((56,12))<.42] = np.nan
    got = audit.independent_distances(panel,np.arange(56))
    for matrix,flag in zip(got,[(True,False),(False,True),(False,False)],strict=True):
        np.testing.assert_allclose(matrix,distances(panel,*flag),rtol=0.,atol=1.e-11)


def test_separate_fields_have_same_entries_and_memberships():
    old = model.prior.src
    previous = labels()+old.primary.NAMES+old.prior.src.NAMES+old.NAMES
    names,entries,groups = score.field(previous+model.NAMES)
    expected,rows,sets = audit.registry(previous+model.NAMES)
    assert names==expected and list(groups)==audit.KEYS
    np.testing.assert_array_equal(entries,[(r[0],r[-1]) for r in rows])
    for g,s in zip(groups.values(),sets,strict=True):
        np.testing.assert_array_equal(g,s)


def test_feature_values_with_and_without_any_usable_neighbor():
    m = np.zeros((4,4,16))
    m[0,3,:] = np.nan
    m[1,3,6:15] = np.arange(9)
    m[2,3,6:15] = 4.
    m[3,3] = np.nan
    dist = np.arange(4)[None,:].astype(float)
    expected = np.arange(3)+75.
    source = np.array([[1,2,3]])
    actual = audit.expose(m,source,dist,np.array([0,0,0]),np.array([3,3,3]),expected,np.zeros(3))
    np.testing.assert_allclose(actual[:,:9],np.tile(np.arange(9)/2+2.,(3,1)))
    np.testing.assert_array_equal(actual[:,10],-expected)
    np.testing.assert_array_equal(actual[:,11:14],np.tile([2.,3.,2.],(3,1)))
    empty = audit.expose(m,source*0-1,dist,np.array([0,0,0]),np.array([3,3,3]),expected,np.zeros(3))
    np.testing.assert_array_equal(empty,0.)


def test_reconstruction_including_history_fold_exclusion_and_repeated_doses():
    import pandas as pd
    rng = np.random.default_rng(451)
    slots = np.repeat(np.arange(70),7)
    frame = pd.DataFrame(dict(pair=slots,experiment=slots,plate=slots,first=slots,second=slots+1,
                              dose_a=0.,dose_b=1.,line=np.tile(np.arange(7),70)))
    queries = [0,6,7,9,10,14,15,16]
    history = frame.drop(queries)
    query = frame.iloc[queries]
    rows = pd.concat([history,query],ignore_index=True)
    raw = rng.uniform(-5.,120.,size=(len(rows),2,3))
    rows[['a0','a1','a2','b0','b1','b2']] = raw.reshape(len(rows),6)
    y = rng.normal(60.,9.,size=(len(history),3,3))
    start = rng.normal(50.,12.,size=len(query))
    forecast = model.features(rows,raw,y,start)
    check = audit.reconstruct(rows.iloc[:len(y)],rows.iloc[len(y):],y,start,forecast)
    assert check['feature_gap']<1.e-10 and check['history']==len(y)
